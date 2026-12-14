"""Bounded CPU OCR preprocessing, digit segmentation and safe arithmetic."""
import re
from fractions import Fraction

import numpy as np
from PIL import Image
from scipy import ndimage
from .vision28 import preprocess28, prob28, decide, NAMES

MAX_DIGITS = 12
SEQ_WIDTH = 256
SEQ_HEIGHT = 32


def ink_plane(image):
    g = np.asarray(image.convert('L'), dtype=np.float32) / 255
    bg = float(np.median(np.r_[g[0], g[-1], g[:, 0], g[:, -1]]))
    ink = np.clip(bg - g if bg > .5 else g - bg, 0, 1)
    peak = float(ink.max())
    if peak < .2:
        raise ValueError('No high-contrast handwriting found.')
    ink /= peak
    mask = ink > .18
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    good = sizes >= max(3, int(mask.sum() * .001))
    good[0] = False
    mask = good[labels]
    if mask.sum() < 4 or mask.mean() > .85:
        raise ValueError('Use distinct, high-contrast writing on a plain background.')
    # Remove isolated noise, but retain antialiasing near valid strokes.
    ink *= ndimage.binary_dilation(mask, iterations=1)
    return ink, mask


def ink_bounds(mask):
    points = np.argwhere(mask)
    y0, x0 = points.min(0)
    y1, x1 = points.max(0)+1
    return int(x0), int(y0), int(x1), int(y1)


def column_regions(mask):
    active = mask.any(axis=0)
    edges = np.diff(np.r_[False, active, False].astype(np.int8))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    # Merge tiny gaps only, preserving a genuine gap between digits.
    _, y0, _, y1 = ink_bounds(mask)
    gap = max(1, round((y1-y0)*.015))
    spans = []
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        if spans and a-spans[-1][1] <= gap:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def digit_pixels(ink, mask, left, right):
    _, y0, _, y1 = ink_bounds(mask[:, left:right])
    crop = ink[y0:y1, left:right]
    # Preserve white margins for the existing polarity detector.
    padding = max(3, int(np.ceil(max(crop.shape) * .08)))
    image = Image.fromarray(np.uint8(np.rint(255*(1-np.pad(crop, padding)))))
    return preprocess28(image), [left, y0, right, y1]


def recognize_digits(image, weights, mode):
    ink, mask = ink_plane(image)
    spans = column_regions(mask)
    if mode == 'single' and len(spans) != 1:
        raise ValueError('Multiple regions detected. Use separated-digits or sequence mode.')
    if not 1 <= len(spans) <= MAX_DIGITS:
        raise ValueError('Draw at most 12 separated digits in one line.')
    out = []
    for left, right in spans:
        _, y0, _, y1 = ink_bounds(mask[:, left:right])
        wide = (right-left) > (y1-y0)*1.25
        if wide and mode == 'single':
            raise ValueError('A region is unusually wide. Use connected-sequence mode.')
        x, box = digit_pixels(ink, mask, left, right)
        scores = {n: prob28(n, x, weights)[0] for n in NAMES}
        d = decide(scores)
        # A wide region may be a squat digit or merged digits. Keep the other
        # valid regions and show this candidate, but do not accept it blindly.
        if wide:
            d['accepted'] = False
            d['prediction'] = None
            d['reasons'].append(
                'Wide region: verify the candidate or redraw; touching digits may need sequence mode.'
            )
        out.append({**d, 'box': box, 'pixels': x.tolist(),
                    'models': [{'name': n, 'prediction': int(p.argmax()),
                                'score': float(p.max())} for n,p in scores.items()]})
    candidate = ''.join(str(d['candidate']) for d in out)
    display = ''.join(str(d['prediction']) if d['accepted'] else '?' for d in out)
    accepted = all(d['accepted'] for d in out)
    return {'candidate': candidate, 'prediction': display if accepted else None,
            'display': display, 'accepted': accepted, 'digits': out,
            'warning': 'Confidence policy is calibrated on MNIST, not your handwriting. '
                       'Connected or overlapping digits need sequence mode.'}


def sequence_pixels(image):
    ink, mask = ink_plane(image)
    x0,y0,x1,y1 = ink_bounds(mask)
    crop = ink[y0:y1,x0:x1]
    h,w = crop.shape
    scale = min(26/h, (SEQ_WIDTH-4)/w)
    nh,nw = max(1,round(h*scale)),max(1,round(w*scale))
    img = Image.fromarray(np.uint8(np.rint(crop*255))).resize((nw,nh),Image.Resampling.LANCZOS)
    a = np.zeros((SEQ_HEIGHT,SEQ_WIDTH),np.float32)
    y=(SEQ_HEIGHT-nh)//2
    a[y:y+nh,2:2+nw]=np.asarray(img,np.float32)/255
    return a


def text_line_image(image):
    ink,mask=ink_plane(image)
    x0,y0,x1,y1=ink_bounds(mask)
    crop=ink[y0:y1,x0:x1]
    return Image.fromarray(np.uint8(np.rint(255*(1-np.pad(crop, 8))))).convert('RGB')


def calculate(expression):
    """One-line integer arithmetic. No eval, arbitrary code, or implicit multiplication."""
    if not isinstance(expression,str) or len(expression)>80:
        raise ValueError('Expression too long.')
    expression = expression.translate(str.maketrans({'×':'*','÷':'/','−':'-','x':'*','X':'*'}))
    expression = ''.join(expression.split())
    expression = expression.removesuffix('=')
    if not re.fullmatch(r'[0-9]{1,6}(?:[+*/-][0-9]{1,6}){1,3}',expression):
        raise ValueError('Use 2–4 unsigned integers with +, -, ×, or ÷; optional final =.')
    tokens = re.findall(r'[0-9]+|[+*/-]',expression)
    # Fold multiplicative operators first, then addition/subtraction.
    terms = [Fraction(int(tokens[0]))]
    for op, raw in zip(tokens[1::2],tokens[2::2]):
        n=Fraction(int(raw))
        if op == '*': terms[-1] *= n
        elif op == '/':
            if not n: raise ValueError('Division by zero.')
            terms[-1] /= n
        else: terms.append(n if op == '+' else -n)
    result=sum(terms,Fraction(0))
    return {'expression':expression,'exact':str(result),
            'approximate':float(result),'method':'deterministic rational arithmetic'}
