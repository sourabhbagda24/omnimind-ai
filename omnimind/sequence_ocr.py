"""Compact CNN + bidirectional GRU + CTC sequence recognizer."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

ALPHABET='0123456789+-*/='


class CRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                  nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                                  nn.Conv2d(16,24,3,padding=1),nn.ReLU(),nn.MaxPool2d((2,1)))
        self.rnn=nn.GRU(24*4,48,bidirectional=True,batch_first=True)
        self.head=nn.Linear(96,len(ALPHABET)+1)

    def forward(self,x):
        x=self.vision(x).permute(0,3,1,2).flatten(2)
        x,_=self.rnn(x)
        return self.head(x)


def decode_ctc(ids, scores=None):
    """Collapse repeats before deleting blank (0); repeated digits remain possible."""
    text=[]; confidence=[]; prev=None
    for i,k in enumerate(ids):
        k=int(k)
        if not 0 <= k <= len(ALPHABET): raise ValueError('Invalid CTC token')
        if k and k!=prev:
            text.append(ALPHABET[k-1]); confidence.append(float(scores[i]) if scores is not None else 1.)
        elif k and scores is not None and confidence:
            confidence[-1]=max(confidence[-1],float(scores[i]))
        prev=k
    return ''.join(text), min(confidence,default=0.)


def infer_sequence(model,pixels):
    model.eval()
    with torch.inference_mode():
        p=model(torch.from_numpy(pixels[None,None]).float())[0].softmax(-1)
        score,ids=p.max(-1)
    greedy, confidence = decode_ctc(ids.tolist(),score.tolist())
    log_probs = p.clamp_min(1e-30).log().numpy()
    candidate = prefix_beam(log_probs,width=4)
    if candidate != greedy:
        confidence = aligned_confidence(log_probs,candidate)
    return candidate, confidence


def prefix_beam(log_probs, width=8):
    """Sum CTC alignment mass for each prefix, keeping the best prefixes each frame."""
    neg = float('-inf')
    beams = {(): (0.0, neg)}

    def logadd(a, b):
        a,b = (a,b) if a >= b else (b,a)
        return a if b == neg else a+math.log1p(math.exp(b-a))

    for row in log_probs.tolist():
        next_beams = {}

        def add(prefix, blank=neg, symbol=neg):
            old_blank, old_symbol = next_beams.get(prefix, (neg,neg))
            next_beams[prefix] = (logadd(old_blank, blank), logadd(old_symbol, symbol))

        for prefix, (blank, symbol) in beams.items():
            total = logadd(blank, symbol)
            add(prefix, blank=total+row[0])
            for index, score in enumerate(row[1:], 1):
                if prefix and index == prefix[-1]:
                    add(prefix, symbol=symbol+score)
                    add((*prefix,index), symbol=blank+score)
                else:
                    add((*prefix,index), symbol=total+score)
        beams = dict(sorted(next_beams.items(), key=lambda item: logadd(*item[1]), reverse=True)[:width])
    return ''.join(ALPHABET[index-1] for index in next(iter(beams)))


def aligned_confidence(log_probs, candidate):
    """Minimum character peak on the best CTC path for the selected transcript."""
    if not candidate:
        return 0.0
    tokens = np.zeros(2*len(candidate)+1,dtype=np.intp)
    tokens[1::2] = [ALPHABET.index(char)+1 for char in candidate]
    count = len(tokens)
    skip = np.r_[False,False,(tokens[2:] != 0) & (tokens[2:] != tokens[:-2])]
    score = np.full(count,-np.inf)
    score[:2] = log_probs[0,tokens[:2]]
    history = []
    for row in log_probs[1:]:
        choices = np.stack((score,np.r_[-np.inf,score[:-1]],
                            np.where(skip,np.r_[-np.inf,-np.inf,score[:-2]],-np.inf)))
        back = choices.argmax(axis=0)
        history.append(back)
        score = choices[back,np.arange(count)] + row[tokens]
    state = count-1 if score[-1] > score[-2] else count-2
    if not np.isfinite(score[state]):
        return 0.0
    states = [state]
    for back in reversed(history):
        state -= int(back[state])
        states.append(state)
    ids = tokens[states[::-1]]
    scores = np.exp(log_probs[np.arange(len(ids)),ids])
    return decode_ctc(ids,scores)[1]


def sequence_probabilities(model, batch, vertical_shift=0):
    """Average aligned frame probabilities for small vertical translations."""
    if not vertical_shift:
        return model(batch).softmax(-1)
    lower = torch.nn.functional.pad(batch[:,:,:-vertical_shift], (0,0,vertical_shift,0))
    upper = torch.nn.functional.pad(batch[:,:,vertical_shift:], (0,0,0,vertical_shift))
    size = len(batch)
    main, down, up = model(torch.cat([batch, lower, upper])).softmax(-1).split(size)
    return (main + down + up) / 3


def save_bundle(path,model,report):
    path=Path(path)
    path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(path/'weights.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    (path/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    hashes={n:hashlib.sha256((path/n).read_bytes()).hexdigest() for n in ('weights.npz','report.json')}
    (path/'manifest.json').write_text(json.dumps({'sha256':hashes},indent=2),encoding='utf-8')


def load_bundle(path):
    path=Path(path)
    manifest=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if set(manifest['sha256'])!={'weights.npz','report.json'}: raise ValueError('Invalid sequence manifest')
    for n,h in manifest['sha256'].items():
        if hashlib.sha256((path/n).read_bytes()).hexdigest()!=h: raise ValueError('Sequence artifact checksum mismatch: '+n)
    model=CRNN()
    with np.load(path/'weights.npz',allow_pickle=False) as f:
        model.load_state_dict({k:torch.from_numpy(f[k].copy()) for k in f.files},strict=True)
    return model.eval(),json.loads((path/'report.json').read_text(encoding='utf-8'))
