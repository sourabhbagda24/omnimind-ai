"""CPU CTC training on synthetic strings of disjoint MNIST glyphs + generated operators.
Synthetic evaluation is NOT a real connected-handwriting benchmark.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,copy,gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image,ImageDraw
from sklearn.model_selection import train_test_split
from research.train_mnist import get_data
from omnimind.ocr_core import sequence_pixels
from omnimind.sequence_ocr import CRNN,ALPHABET,decode_ctc,save_bundle


def operator_image(ch,rng):
    im=Image.new('L',(24,28)); d=ImageDraw.Draw(im)
    w=int(rng.integers(2,5)); j=int(rng.integers(-2,3))
    if ch in '+-=':
        d.line((3,14+j,21,14+j),fill=255,width=w)
        if ch=='+': d.line((12+j,5,12+j,23),fill=255,width=w)
        if ch=='=':
            im=Image.new('L',(24,28)); d=ImageDraw.Draw(im)
            for y in (10,18): d.line((3,y+j,21,y+j),fill=255,width=w)
    elif ch=='*':
        d.line((4,5,20,23),fill=255,width=w); d.line((4,23,20,5),fill=255,width=w)
    elif ch=='/':
        if rng.random()<.5: d.line((5,24,19,4),fill=255,width=w)
        else:
            d.line((3,14,21,14),fill=255,width=w)
            for y in (5,23): d.ellipse((10,y-2,14,y+2),fill=255)
    return im


def make_line(text,group,images,classes,rng):
    line=Image.new('L',(500,48)); x=5
    for ch in text:
        if ch.isdigit():
            idx=int(rng.choice(classes[int(ch)]))
            glyph=Image.fromarray(images[idx]).convert('L')
        else: glyph=operator_image(ch,rng)
        bbox=glyph.point(lambda p:255 if p>45 else 0).getbbox()
        if bbox: glyph=glyph.crop(bbox)
        height=int(rng.integers(24,33)) if ch.isdigit() else int(rng.integers(13,24))
        width=max(3,round(glyph.width*height/max(1,glyph.height)*rng.uniform(.85,1.15)))
        # Operators should retain a realistic width and height, especially minus/equal.
        if ch in '-=': height=int(rng.integers(5,8) if ch=='-' else rng.integers(11,15)); width=int(rng.integers(14,24))
        width=min(width,40)
        glyph=glyph.resize((width,height),Image.Resampling.BILINEAR)
        glyph=glyph.rotate(float(rng.uniform(-9,9)),Image.Resampling.BILINEAR,expand=True)
        y=max(1,min(48-glyph.height-1,(48-glyph.height)//2+int(rng.integers(-3,4))))
        # Paste using max so touching strokes do not erase prior glyphs.
        region=np.asarray(line.crop((x,y,x+glyph.width,y+glyph.height)))
        line.paste(Image.fromarray(np.maximum(region,np.asarray(glyph))),(x,y))
        gap=int(rng.integers(-5,2)) if group=='touching' else int(rng.integers(4,10))
        x+=max(4,glyph.width+gap)
    return sequence_pixels(Image.fromarray(255-np.asarray(line)))


class Strings(Dataset):
    def __init__(self,x,y,n,seed,short=False,indices=None):
        self.x=x
        ids=np.arange(len(y)) if indices is None else indices
        self.classes=[ids[y[ids]==i] for i in range(10)]
        self.n=n; self.seed=seed; self.short=short
    def __len__(self): return self.n
    def __getitem__(self,i):
        rng=np.random.default_rng(self.seed+i)
        group=('spaced','touching','equation')[i%3]
        if group=='equation':
            limit=10 if self.short else 100
            text=str(int(rng.integers(0,limit)))+str(rng.choice(list('+-*/')))+str(int(rng.integers(1,limit)))
            if rng.random()<.35: text+='='
        else: text=''.join(map(str,rng.integers(0,10,size=int(rng.integers(1,4 if self.short else 9)))))
        pixels=make_line(text,group,self.x,self.classes,rng)
        return torch.from_numpy(pixels[None]),text,group


def collate(rows):
    x,txt,group=zip(*rows)
    target=[ALPHABET.index(c)+1 for s in txt for c in s]
    return torch.stack(x),torch.tensor(target,dtype=torch.long),torch.tensor([len(s) for s in txt]),txt,group


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        new=[i]
        for j,d in enumerate(b,1): new.append(min(new[-1]+1,row[j]+1,row[j-1]+(c!=d)))
        row=new
    return row[-1]


def assess(model,loader):
    model.eval(); out={k:{'n':0,'exact':0,'edits':0,'chars':0} for k in ('spaced','touching','equation')}
    with torch.inference_mode():
        for x,_,_,txt,groups in loader:
            paths=model(x).argmax(-1).tolist()
            for path,target,g in zip(paths,txt,groups):
                pred,_=decode_ctc(path); r=out[g]; r['n']+=1; r['exact']+=pred==target
                r['edits']+=edit_distance(target,pred); r['chars']+=len(target)
    return {k:{'n':v['n'],'exact_match':v['exact']/max(1,v['n']),'cer':v['edits']/max(1,v['chars'])} for k,v in out.items()}


def checkpoint_save(path, payload):
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--train-count', type=int, default=9000)
    ap.add_argument('--eval-count', type=int, default=600)
    ap.add_argument('--output', type=Path, default=Path('artifacts_sequence'))
    ap.add_argument('--mnist-source', type=Path, default=Path('artifacts_mnist28'))
    ap.add_argument('--smoke-uci', action='store_true')
    ap.add_argument('--batch-size', type=int, choices=[1,2,4,8,16,32], default=4)
    ap.add_argument('--eval-batch-size', type=int, choices=[1,2,4,8,16,32], default=4)
    ap.add_argument('--resume', action='store_true', help='Resume own local checkpoint')
    ap.add_argument('--no-mkldnn', action='store_true', help='Alternative CPU kernel if allocation fails')
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit('Output exists; choose another directory or verify existing bundle.')
    if min(args.epochs,args.train_count,args.eval_count)<1 or args.eval_count<3:
        raise SystemExit('Invalid experiment size.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ck = args.output.with_name(args.output.name + '.checkpoint.pt')
    if args.resume and not ck.is_file():
        raise SystemExit('No checkpoint found. Start without --resume.')
    if ck.exists() and not args.resume:
        raise SystemExit('Checkpoint exists. Use --resume or choose another --output.')
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.no_mkldnn:
        torch.backends.mkldnn.enabled = False
    if args.smoke_uci:
        from sklearn.datasets import load_digits
        d=load_digits()
        x=np.stack([np.asarray(Image.fromarray(np.uint8(i*255/16)).resize((28,28),Image.Resampling.BILINEAR)) for i in d.images])
        y=d.target
        tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
        xt,yt=x[te],y[te]; x,y=x[tr],y[tr]
        valsize=.2; source='UCI smoke only'
    else:
        x,y,xt,yt=get_data()
        valsize=5000; source='MNIST official split + synthetic operators'
    tr,va=train_test_split(np.arange(len(y)),test_size=valsize,stratify=y,random_state=42)
    train=Strings(x,y,args.train_count,10000,indices=tr)
    short=Strings(x,y,args.train_count,110000,short=True,indices=tr)
    val=Strings(x,y,args.eval_count,200000,indices=va)
    test=Strings(xt,yt,args.eval_count,400000)
    def loader(ds,training=False,epoch=0):
        return DataLoader(ds,batch_size=args.batch_size if training else args.eval_batch_size,
                          shuffle=training,num_workers=0,pin_memory=False,collate_fn=collate,
                          generator=torch.Generator().manual_seed(4200+epoch))
    model=CRNN(); initialization='random'
    if not args.resume and not args.smoke_uci and (args.mnist_source/'manifest.json').is_file():
        from omnimind.vision28 import load_bundle as load_mnist
        a,_=load_mnist(args.mnist_source)
        with torch.no_grad():
            for layer,key in ((model.vision[0],'c1'),(model.vision[3],'c2')):
                layer.weight.copy_(torch.from_numpy(a[key+'w']))
                layer.bias.copy_(torch.from_numpy(a[key+'b']))
        del a,_
        initialization='MNIST CNN convolution transfer'
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    ctc=nn.CTCLoss(blank=0,zero_infinity=False)
    history=[]; best=(-1.,float('-inf')); state=None; start_epoch=0
    config={'dataset':source,'train_count':args.train_count,'eval_count':args.eval_count,
            'effective_batch':32,'curriculum':'first_two_short'}
    if args.resume:
        # Only load the local checkpoint created by this script; never third-party files.
        saved=torch.load(ck,map_location='cpu',weights_only=True)
        if saved['config']!=config:
            raise SystemExit('Checkpoint configuration mismatch. Use the same counts and dataset.')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        history=saved['history']; best=tuple(saved['best']); state=saved['best_model']
        start_epoch=saved['epoch']; initialization=saved['initialization']
        del saved
        if args.epochs<start_epoch:
            raise SystemExit('--epochs must be at least the completed epoch count.')
        print('Resuming after epoch',start_epoch,flush=True)
    gc.collect()
    for ep in range(start_epoch,args.epochs):
        model.train(); loss_sum=0.; seen=0; pending=0
        current=short if ep<2 else train
        batches=loader(current,True,ep)
        opt.zero_grad(set_to_none=True)
        for step,(bx,target,lengths,_,_) in enumerate(batches,1):
            z=model(bx).log_softmax(-1).transpose(0,1)
            lens=torch.full((len(bx),),z.shape[0],dtype=torch.long)
            loss=ctc(z,target,lens,lengths)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite CTC loss')
            n=len(bx)
            (loss*n).backward()
            pending+=n; seen+=n; loss_sum+=float(loss.detach())*n
            del z,lens,loss,bx,target,lengths
            if pending>=32 or step==len(batches):
                for p in model.parameters():
                    if p.grad is not None: p.grad.div_(pending)
                nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step(); opt.zero_grad(set_to_none=True); pending=0
            if step%250==0:
                print(f'Epoch {ep+1}/{args.epochs}: {step}/{len(batches)} batches',flush=True)
        metrics=assess(model,loader(val))
        score=(float(np.mean([r['exact_match'] for r in metrics.values()])),
               -float(np.mean([r['cer'] for r in metrics.values()])))
        h={'epoch':ep+1,'loss':loss_sum/max(1,seen),'validation':metrics,
           'batch_size':args.batch_size,'eval_batch_size':args.eval_batch_size}
        history.append(h)
        if score>best:
            best=score; state=copy.deepcopy(model.state_dict())
        checkpoint_save(ck,{'config':config,'epoch':ep+1,'model':model.state_dict(),
                            'optimizer':opt.state_dict(),'history':history,'best':best,
                            'best_model':state,'initialization':initialization})
        print(h,flush=True)
        print('Checkpoint saved:',ck,flush=True)
        gc.collect()
    model.load_state_dict(state)
    report={'dataset':source,'scope':'Synthetic digit strings, simulated touching, and generated arithmetic operators; not real handwritten-line evaluation.',
            'train_strings':args.train_count,'test_strings':args.eval_count,'history':history,
            'test':assess(model,loader(test)), 'parameters':sum(p.numel() for p in model.parameters()),
            'initialization':initialization,'smoke_only':args.smoke_uci,
            'effective_batch_size':32,'cpu_threads':1}
    save_bundle(args.output,model,report)
    print('Saved:',args.output,report['test'],flush=True)

if __name__=='__main__': main()
