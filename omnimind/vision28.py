
"""MNIST 28x28 preprocessing and numeric CPU inference."""

from pathlib import Path

import hashlib
import json
import numpy as np

from PIL import Image
from scipy import ndimage

from .models import conv, pool, softmax


NAMES = ('logistic', 'svm', 'cnn')


def preprocess28(image):

    g = np.asarray(
        image.convert('L'),
        dtype=np.float32
    ) / 255

    edge = np.r_[
        g[0],
        g[-1],
        g[:, 0],
        g[:, -1]
    ]

    bg = float(np.median(edge))

    ink = np.clip(
        bg - g if bg > .5 else g - bg,
        0,
        1
    )

    peak = float(ink.max())

    if peak < .20:
        raise ValueError(
            'No high-contrast digit found.'
        )

    ink /= peak

    mask = ink > .18
    points = np.argwhere(mask)

    if len(points) < 4 or mask.mean() > .85:

        raise ValueError(
            'Draw one distinct digit.'
        )

    y0, x0 = points.min(0)
    y1, x1 = points.max(0) + 1

    crop = ink[y0:y1, x0:x1]

    h, w = crop.shape

    scale = min(20 / h, 20 / w)

    nh = max(1, round(h * scale))
    nw = max(1, round(w * scale))

    small = Image.fromarray(
        np.uint8(np.rint(255 * crop))
    ).resize(
        (nw, nh),
        Image.Resampling.LANCZOS
    )

    a = np.zeros(
        (28, 28),
        np.float32
    )

    y = (28 - nh) // 2
    x = (28 - nw) // 2

    a[y:y + nh, x:x + nw] = (
        np.asarray(small, np.float32) / 255
    )

    cy, cx = ndimage.center_of_mass(a)

    a = ndimage.shift(
        a,
        (
            np.clip(13.5 - cy, -3, 3),
            np.clip(13.5 - cx, -3, 3)
        ),
        order=1,
        mode='constant',
        cval=0,
        prefilter=False
    )

    return np.clip(
        a, 0, 1
    ).astype(np.float32)


def features(x):

    return (
        np.asarray(x, np.float32)
        .reshape(-1, 28, 28)
        .reshape(-1, 14, 2, 14, 2)
        .mean((2, 4))
        .reshape(-1, 196)
    )


def logits28(name, x, a):

    x = np.asarray(
        x,
        np.float32
    ).reshape(-1, 28, 28)

    if name == 'logistic':

        return (
            x.reshape(-1, 784)
            @ a['lr_w'].T
            + a['lr_b']
        )

    if name == 'svm':

        f = features(x)

        sv = a['sv']

        d = np.maximum(
            (f * f).sum(1)[:, None]
            + (sv * sv).sum(1)[None, :]
            - 2 * f @ sv.T,
            0
        )

        return (
            np.exp(-float(a['gamma']) * d)
            @ a['sv_coef'].T
            + a['sv_b']
        )

    if name == 'cnn':

        h = pool(
            np.maximum(
                conv(
                    x[:, None],
                    a['c1w'],
                    a['c1b']
                ),
                0
            )
        )

        h = pool(
            np.maximum(
                conv(
                    h,
                    a['c2w'],
                    a['c2b']
                ),
                0
            )
        )

        return (
            h.reshape(len(x), -1)
            @ a['fcw'].T
            + a['fcb']
        )

    raise ValueError('Unknown model')


def prob28(name, x, a):

    return softmax(
        logits28(name, x, a)
        / float(a['temp_' + name])
    )


def decide(scores):

    """Conservative prediction acceptance policy."""

    c = scores['cnn']
    s = scores['svm']

    k = int(c.argmax())

    reasons = []

    if k != int(s.argmax()):

        reasons.append(
            'CNN and SVM disagree'
        )

    if min(
        float(c.max()),
        float(s.max())
    ) < .80:

        reasons.append(
            'CNN or SVM score below 80%'
        )

    if min(
        float(
            np.sort(p)[-1]
            - np.sort(p)[-2]
        )
        for p in (c, s)
    ) < .20:

        reasons.append(
            'Small gap between top two classes'
        )

    return {

        'prediction': (
            None if reasons else k
        ),

        'candidate': k,

        'accepted': not reasons,

        'reasons': reasons

    }


def load_bundle(directory):

    path = Path(directory)

    manifest = json.loads(
        (path / 'manifest.json').read_text(
            encoding='utf-8'
        )
    )

    if set(manifest['sha256']) != {
        'weights.npz',
        'report.json'
    }:

        raise ValueError(
            'Invalid MNIST manifest'
        )

    for name, digest in manifest['sha256'].items():

        actual = hashlib.sha256(
            (path / name).read_bytes()
        ).hexdigest()

        if actual != digest:

            raise ValueError(
                'MNIST artifact checksum mismatch: '
                + name
            )

    with np.load(
        path / 'weights.npz',
        allow_pickle=False
    ) as f:

        weights = {
            k: f[k]
            for k in f.files
        }

    report = json.loads(
        (path / 'report.json').read_text(
            encoding='utf-8'
        )
    )

    return weights, report
