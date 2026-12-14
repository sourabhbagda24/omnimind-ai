"""Measure decoder and alignment variants on disjoint seeded synthetic OCR lines."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from omnimind.sequence_ocr import decode_ctc, load_bundle, prefix_beam, sequence_probabilities
from research.train_mnist import get_data
from research.train_sequence import Strings, collate, edit_distance


def compare(model, rows, candidates):
    result = {}
    for shift, beam in candidates:
        totals = {group:{'correct':0,'n':0,'edits':0,'chars':0} for group in ('spaced','touching','equation')}
        start = time.perf_counter()
        with torch.inference_mode():
            for x,_,_,truth,groups in rows:
                probs = sequence_probabilities(model,x,shift)
                for p,want,group in zip(probs,truth,groups):
                    prediction = prefix_beam(p.clamp_min(1e-30).log().numpy(),4) if beam else decode_ctc(p.argmax(-1).tolist())[0]
                    tally=totals[group]
                    tally['n']+=1
                    tally['correct']+=prediction==want
                    tally['edits']+=edit_distance(want,prediction)
                    tally['chars']+=len(want)
        result[f'{shift}-{beam}'] = {'groups':totals,'seconds':time.perf_counter()-start}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--count',type=int,default=300)
    args=p.parse_args()
    torch.set_num_threads(1)
    _,_,images,labels=get_data()
    first, latter=train_test_split(range(len(labels)),test_size=.5,random_state=249, stratify=labels)
    model,_=load_bundle('artifacts_sequence')
    candidates=((0,False),(0,True),(1,False),(2,False),(1,True),(2,True))
    def loader(ids, seed):
        return DataLoader(Strings(images,labels,args.count,seed,indices=np.array(ids)),
                          batch_size=8,collate_fn=collate)
    validation=compare(model,loader(first,77721),candidates)
    def rank(candidate):
        group=validation[f'{candidate[0]}-{candidate[1]}']['groups']['touching']
        return (group['correct'],-group['edits'])
    choice=max(candidates,key=rank)
    test=compare(model,loader(latter,88459),dict.fromkeys(((0,False),choice)))
    result={'dataset':'Synthetic strings composed from disjoint official MNIST test glyphs',
            'glyph_split_seed':249,'validation_seed':77721,'test_seed':88459,'selection':validation,
            'selected':choice,'heldout':test}
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
