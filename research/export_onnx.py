"""Optional ONNX export and numerical parity; requires onnx and onnxruntime."""
from pathlib import Path
import numpy as np
import torch
from research.train_vision import Student
from omnimind.models import logits

def main():
    root=Path('artifacts'); out=Path('exports'); out.mkdir(exist_ok=True)
    with np.load(root/'vision.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
    m=Student()
    with torch.no_grad():
        for layer,k in [(m.fc1,1),(m.fc2,2)]:layer.weight.copy_(torch.from_numpy(a[f's_w{k}']));layer.bias.copy_(torch.from_numpy(a[f's_b{k}']))
    m.eval(); dest=out/'student.onnx'; torch.onnx.export(m,torch.zeros((1,64)),str(dest),input_names=['pixels'],output_names=['logits'],dynamic_axes={'pixels':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
    import onnxruntime as ort
    sess=ort.InferenceSession(str(dest),providers=['CPUExecutionProvider']); x=np.random.default_rng(42).random((10,64),dtype=np.float32); pred=sess.run(None,{'pixels':x})[0]; np.testing.assert_allclose(pred,logits('student',x,a),rtol=1e-4,atol=1e-4); print('ONNX parity passed:',dest)
if __name__=='__main__':main()
