"""Export and compare the pinned CIFAR-10 ResNet-20 without training."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from omnimind.realworld_worker import ART, load_photo_onnx, photo_ort_session, resnet_photo_pixels, torch_cpu
from research.photo_cpu import evaluate, inputs, samples

SOURCE = 'https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt'
SHA256 = '4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8'


def export(weights, path):
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA256:
        raise ValueError('ResNet-20 checkpoint checksum mismatch.')
    torch = torch_cpu()
    from torch import nn
    from torchvision.models.resnet import BasicBlock

    class ResNet20(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3,16,3,padding=1,bias=False)
            self.bn1 = nn.BatchNorm2d(16)
            self.layer1 = nn.Sequential(*(BasicBlock(16,16) for _ in range(3)))
            self.layer2 = self.stage(16,32)
            self.layer3 = self.stage(32,64)
            self.fc = nn.Linear(64,10)

        @staticmethod
        def stage(source, target):
            skip = nn.Sequential(nn.Conv2d(source,target,1,stride=2,bias=False),nn.BatchNorm2d(target))
            return nn.Sequential(BasicBlock(source,target,2,skip),BasicBlock(target,target),BasicBlock(target,target))

        def forward(self, pixels):
            features = self.bn1(self.conv1(pixels)).relu()
            features = self.layer3(self.layer2(self.layer1(features)))
            return self.fc(features.mean(dim=(2,3)))

    model = ResNet20().eval()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    probe = torch.randn(2,3,32,32,generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        torch.onnx.export(model,probe,path,input_names=['pixels'],output_names=['logits'],opset_version=17,
                          dynamic_axes={'pixels':{0:'batch'},'logits':{0:'batch'}},dynamo=False)
        reference = model(probe).numpy()
    candidate = photo_ort_session(path)
    np.testing.assert_allclose(candidate.run(None,{'pixels':probe.numpy()})[0],reference,rtol=1e-4,atol=1e-4)
    return candidate


def compare(rows, baseline, candidate):
    labels = np.array([label for _,label in rows])
    old, old_predictions = evaluate(lambda pixels: baseline.run(None,{'pixels':pixels})[0],
                                    inputs(rows,'bilinear'),labels)
    image_batch = []
    for path,_ in rows:
        with Image.open(path) as image:
            image_batch.append(resnet_photo_pixels(image)[None])
    new, new_predictions = evaluate(lambda pixels: candidate.run(None,{'pixels':pixels})[0],image_batch,labels)
    old_correct, new_correct = old_predictions==labels, new_predictions==labels
    return {'mobilenetv3_onnx':old,'resnet20_onnx':new,'gained':int((new_correct & ~old_correct).sum()),
            'lost':int((old_correct & ~new_correct).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('weights','license','validation','heldout','output'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.output.mkdir()
    network = args.output/'photo_fp32.onnx'
    validation, heldout = samples(args.validation), samples(args.heldout)
    if {path.read_bytes() for path,_ in validation}.intersection(path.read_bytes() for path,_ in heldout):
        raise ValueError('Photo selection and held-out sets overlap.')
    candidate = export(args.weights,network)
    baseline, report = load_photo_onnx(ART/'photo_cpu',ART/'photo','onnx_fp32',())
    result = {'dataset':'CIFAR-10 official test, fixed disjoint selection and reporting slices',
              'selection':compare(validation,baseline,candidate),'torch_onnx_parity':'passed',
              'onnx_bytes':network.stat().st_size}
    if result['selection']['gained'] > result['selection']['lost']:
        result['heldout'] = compare(heldout,baseline,candidate)
    manifest = {'sha256':hashlib.sha256(network.read_bytes()).hexdigest(),'source':SOURCE,
                'source_sha256':SHA256,'classes':report['classes'],'scope':report['scope'],
                'preprocessing':'cifar10_bilinear_32_rgb'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (args.output/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    shutil.copyfile(args.license,args.output/'LICENSE.txt')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
