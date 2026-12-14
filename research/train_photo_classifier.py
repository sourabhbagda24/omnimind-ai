"""Real photo transfer learning on CIFAR-10, separate validation and official test."""
import argparse,copy,hashlib,json,random,time
from pathlib import Path

def main():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader,Subset
    from torchvision.datasets import CIFAR10
    from torchvision.transforms import Compose,Resize,RandomHorizontalFlip,RandomCrop,ToTensor,Normalize
    from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
    from safetensors.torch import save_file
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import f1_score,confusion_matrix
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=4); p.add_argument('--train-limit',type=int,default=20000); p.add_argument('--output',type=Path,default=Path('artifacts_realworld/photo')); a=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('Use CUDA GPU in Kaggle')
    if a.epochs<1 or not 100<=a.train_limit<=45000 or (a.output/'manifest.json').exists(): p.error('Choose positive epochs, 100-45000 training samples and fresh output')
    torch.manual_seed(42); random.seed(42); torch.cuda.reset_peak_memory_stats(0)
    mean=(.485,.456,.406); std=(.229,.224,.225); common=[Resize((96,96)),ToTensor(),Normalize(mean,std)]
    tr=CIFAR10('data/cifar10',train=True,download=True,transform=Compose([RandomCrop(32,padding=4),RandomHorizontalFlip(),*common])); va=CIFAR10('data/cifar10',train=True,download=False,transform=Compose(common)); te=CIFAR10('data/cifar10',train=False,download=True,transform=Compose(common)); y=np.asarray(tr.targets)
    fit,val=train_test_split(np.arange(len(y)),test_size=5000,stratify=y,random_state=42)
    if a.train_limit<len(fit): fit,_=train_test_split(fit,train_size=a.train_limit,stratify=y[fit],random_state=43)
    dl=lambda d,shuffle=False: DataLoader(d,batch_size=64,shuffle=shuffle,num_workers=2,pin_memory=True)
    train,valid,test=dl(Subset(tr,fit.tolist()),True),dl(Subset(va,val.tolist())),dl(te)
    m=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1); m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,10); m=m.cuda(); m.features.requires_grad_(False)
    opt=torch.optim.AdamW(m.classifier.parameters(),lr=.001); criterion=nn.CrossEntropyLoss(); history=[]; best=-1.; state=None; started=time.perf_counter()
    def evaluate(loader):
        m.eval(); yp=[]; yt=[]
        with torch.inference_mode():
            for x,y in loader: yp.extend(m(x.cuda(non_blocking=True)).argmax(1).cpu().tolist()); yt.extend(y.tolist())
        return {'accuracy':float(np.mean(np.asarray(yp)==np.asarray(yt))),'macro_f1':float(f1_score(yt,yp,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(yt,yp,labels=list(range(10))).tolist()}
    for ep in range(a.epochs):
        m.train(); m.features.eval() # frozen backbone including batch-normalization running stats
        losses=[]
        for x,y in train:
            opt.zero_grad(set_to_none=True); loss=criterion(m(x.cuda(non_blocking=True)),y.cuda(non_blocking=True)); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        v=evaluate(valid); row={'epoch':ep+1,'loss':sum(losses)/len(losses),'validation_accuracy':v['accuracy']}; history.append(row); print(row,flush=True)
        if v['accuracy']>best: best=v['accuracy']; state={k:t.detach().cpu().clone().contiguous() for k,t in m.state_dict().items()}
    m.load_state_dict(state); final=evaluate(test); out=a.output; out.mkdir(parents=True,exist_ok=True); save_file(state,str(out/'weights.safetensors'))
    r={'dataset':'CIFAR-10 real photos (official 10,000-image test)','architecture':'MobileNetV3-small, ImageNet frozen feature transfer + trained classification head','classes':tr.classes,'train':len(fit),'validation':len(val),'test':len(te),'models':{'majority_balanced_baseline':{'accuracy':.1},'transfer':final},'history':history,'device':torch.cuda.get_device_name(0),'peak_cuda_bytes':torch.cuda.max_memory_allocated(0),'seconds':time.perf_counter()-started,'scope':'10 low-resolution photo categories; not open-world classification or detection.'}; (out/'report.json').write_text(json.dumps(r,indent=2),encoding='utf-8'); (out/'manifest.json').write_text(json.dumps({n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('weights.safetensors','report.json')}),encoding='utf-8'); print(json.dumps(r,indent=2),flush=True)
if __name__=='__main__':main()
