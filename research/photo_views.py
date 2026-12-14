"""Select a train-free photo ensemble and verify it on the separate held-out slice."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from omnimind.realworld_core import ART
from omnimind.realworld_worker import load_photo_onnx, photo_pixels
from research.photo_cpu import samples


def views(image):
    image = ImageOps.exif_transpose(image).convert('RGB')
    array = np.asarray(image)
    h, w = array.shape[:2]
    dy, dx = round(h * .04), round(w * .04)
    pad = np.pad(array, ((dy,dy),(dx,dx),(0,0)), mode='edge')
    crops = [pad[y:y+h, x:x+w] for y,x in ((dy,dx),(0,0),(0,2*dx),(2*dy,0),(2*dy,2*dx))]
    pixels = [photo_pixels(Image.fromarray(crop)) for crop in crops]
    return np.stack(pixels + [pixel[:,:,::-1] for pixel in pixels])


def probabilities(logits):
    probabilities = np.exp(logits-logits.max(axis=1,keepdims=True))
    return probabilities/probabilities.sum(axis=1,keepdims=True)


def evaluate(rows, fp32, int4):
    predicted = {name:[] for name in ('fp32','fp32_int4','shifted_fp32','shifted_fp32_int4')}
    elapsed = {name:[] for name in predicted}
    for path, _ in rows:
        with Image.open(path) as image:
            pixels = views(image)
        start = time.perf_counter_ns()
        fp = fp32.run(None, {'pixels': pixels[:1]})[0]
        base_ns = time.perf_counter_ns()-start
        start = time.perf_counter_ns()
        small = int4.run(None, {'pixels': pixels[:1]})[0]
        small_ns = time.perf_counter_ns()-start
        start = time.perf_counter_ns()
        shifted = fp32.run(None, {'pixels': pixels[1:]})[0]
        shift_ns = time.perf_counter_ns()-start
        base, tiny, shifted = (probabilities(x) for x in (fp,small,shifted))
        shifted_mix = (base[0]+shifted.sum(axis=0))/len(pixels)
        configurations = {
            'fp32': (base[0],base_ns),
            'fp32_int4': ((base[0]+tiny[0])/2,base_ns+small_ns),
            'shifted_fp32': (shifted_mix,base_ns+shift_ns),
            'shifted_fp32_int4': ((shifted_mix+tiny[0])/2,base_ns+small_ns+shift_ns),
        }
        for name,(scores, duration) in configurations.items():
            predicted[name].append(int(scores.argmax()))
            elapsed[name].append(duration/1e6)
    labels = np.array([label for _,label in rows])
    baseline = np.array(predicted['fp32'])==labels
    result = {}
    for name, guesses in predicted.items():
        correct = np.array(guesses)==labels
        result[name] = {'n':len(labels),'correct':int(correct.sum()),'accuracy':float(correct.mean()),
                        'gained':int((correct & ~baseline).sum()),'lost':int((~correct & baseline).sum()),
                        'model_p50_ms':float(np.median(elapsed[name]))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation', type=Path)
    parser.add_argument('heldout', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    validation, heldout = samples(args.validation), samples(args.heldout)
    if {path.read_bytes() for path,_ in validation}.intersection(path.read_bytes() for path,_ in heldout):
        raise ValueError('Photo selection and held-out sets overlap.')
    root = ART/'photo_cpu'
    fp32, int4 = (load_photo_onnx(root, ART/'photo', engine, ())[0]
                  for engine in ('onnx_fp32','onnx_int4_head'))
    selection = evaluate(validation,fp32,int4)
    chosen = max(selection,key=lambda name:selection[name]['correct'])
    results = evaluate(heldout,fp32,int4)
    evidence = {'dataset':'CIFAR-10 official test, fixed disjoint selection and reporting slices',
                'selection':selection,'chosen_on_selection':chosen,
                'heldout':{name:results[name] for name in dict.fromkeys(('fp32',chosen))}}
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(evidence,out,indent=2)
    print(json.dumps(evidence,indent=2))


if __name__ == '__main__':
    main()
