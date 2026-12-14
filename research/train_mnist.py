
"""CPU training: MNIST CNN, Logistic Regression and RBF SVM."""

import os

for key in (
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'OPENBLAS_NUM_THREADS'
):
    os.environ[key] = '2'

import argparse
import copy
import hashlib
import json
import urllib.request

from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.nn import functional as F

from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from omnimind.vision28 import (
    features,
    logits28,
    decide
)

from omnimind.models import softmax


URL = (
    'https://storage.googleapis.com/'
    'tensorflow/tf-keras-datasets/mnist.npz'
)

SHA = (
    '731c5ac602752760c8e48fbffcf8c3b850'
    'd9dc2a2aedcf2cc48468fc17b673d1'
)


def get_data():

    p = Path('data/mnist.npz')

    p.parent.mkdir(exist_ok=True)

    if not p.exists():

        print(
            'Downloading MNIST...',
            flush=True
        )

        tmp = p.with_suffix('.part')

        urllib.request.urlretrieve(
            URL,
            tmp
        )

        if hashlib.sha256(
            tmp.read_bytes()
        ).hexdigest() != SHA:

            tmp.unlink()

            raise ValueError(
                'MNIST download checksum failed'
            )

        tmp.replace(p)

    if hashlib.sha256(
        p.read_bytes()
    ).hexdigest() != SHA:

        raise ValueError(
            'MNIST file checksum failed. '
            'Delete data/mnist.npz and retry.'
        )

    with np.load(
        p,
        allow_pickle=False
    ) as f:

        return tuple(
            f[k] for k in (
                'x_train',
                'y_train',
                'x_test',
                'y_test'
            )
        )


class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.c1 = nn.Conv2d(
            1, 8, 3,
            padding=1
        )

        self.c2 = nn.Conv2d(
            8, 16, 3,
            padding=1
        )

        self.fc = nn.Linear(
            16 * 7 * 7,
            10
        )

    def forward(self, x):

        x = F.max_pool2d(
            F.relu(self.c1(x)),
            2
        )

        x = F.max_pool2d(
            F.relu(self.c2(x)),
            2
        )

        return self.fc(
            x.flatten(1)
        )


def augment(x):

    n = len(x)

    r = torch.rand(n, 4) * 2 - 1

    angle = r[:, 0] * .22

    c = angle.cos()
    s = angle.sin()

    t = torch.zeros(n, 2, 3)

    t[:, 0, 0] = c * (1 + .13 * r[:, 3])
    t[:, 0, 1] = -s

    t[:, 1, 0] = s
    t[:, 1, 1] = c * (1 + .13 * r[:, 3])

    t[:, 0, 2] = r[:, 1] * .12
    t[:, 1, 2] = r[:, 2] * .12

    x = F.grid_sample(
        x,
        F.affine_grid(
            t,
            x.size(),
            align_corners=False
        ),
        align_corners=False
    )

    thick = (
        torch.rand(n, 1, 1, 1) < .20
    )

    return torch.where(
        thick,
        F.max_pool2d(x, 3, 1, 1),
        x
    )


def tensor(x):

    return (
        torch.from_numpy(
            x.astype(np.float32)
        ).reshape(-1, 1, 28, 28)
        / 255
    )


def cnn_logits(model, x):

    model.eval()

    with torch.no_grad():

        return torch.cat([

            model(tensor(b))

            for b in np.array_split(
                x,
                max(1, (len(x) + 255) // 256)
            )

        ]).numpy()


def train_cnn(x, y, xv, yv, epochs):

    model = CNN()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=.002
    )

    history = []
    best = -1.
    state = None

    for ep in range(epochs):

        model.train()

        losses = []

        for ids in torch.randperm(
            len(x)
        ).split(128):

            idx = ids.numpy()

            xx = tensor(x[idx])

            if torch.rand(()).item() < .65:

                xx = augment(xx)

            z = model(xx)

            loss = F.cross_entropy(

                z,

                torch.from_numpy(
                    y[idx].astype(np.int64)
                )

            )

            opt.zero_grad()

            loss.backward()

            opt.step()

            losses.append(loss.item())

        acc = float(

            (
                cnn_logits(model, xv).argmax(1)
                == yv
            ).mean()

        )

        row = {

            'epoch': ep + 1,

            'loss': float(np.mean(losses)),

            'validation_accuracy': acc

        }

        history.append(row)

        print(row, flush=True)

        if acc > best:

            best = acc

            state = copy.deepcopy(
                model.state_dict()
            )

    model.load_state_dict(state)

    model.eval()

    a = {}

    for name in ('c1', 'c2', 'fc'):

        layer = getattr(model, name)

        a[name + 'w'] = (
            layer.weight.detach().numpy().copy()
        )

        a[name + 'b'] = (
            layer.bias.detach().numpy().copy()
        )

    return model, a, history


def subset(y, n):

    if n >= len(y):

        return np.arange(len(y))

    ids, _ = train_test_split(

        np.arange(len(y)),

        train_size=n,

        stratify=y,

        random_state=42

    )

    return ids


def classical_data(x, y, n):

    ids = subset(y, n)

    u = tensor(x[ids])

    v = torch.cat([

        augment(b)

        for b in u.split(256)

    ])

    return (

        torch.cat((u, v))
        .numpy()
        .reshape(-1, 28, 28),

        np.tile(y[ids], 2)

    )


def fit_classical(x, y, lr_n, svm_n):

    lx, ly = classical_data(
        x, y, lr_n
    )

    print(
        'Training logistic regression...',
        flush=True
    )

    lr = LogisticRegression(

        C=2,

        max_iter=250

    ).fit(
        lx.reshape(-1, 784),
        ly
    )

    a = {

        'lr_w': lr.coef_.astype(
            np.float32
        ),

        'lr_b': lr.intercept_.astype(
            np.float32
        )

    }

    del lx, ly

    sx, sy = classical_data(
        x, y, svm_n
    )

    sx = features(sx)

    gamma = .06

    models = []

    for k in range(10):

        print(
            f'Training RBF SVM class {k}...',
            flush=True
        )

        models.append(

            SVC(
                C=5,
                gamma=gamma,
                cache_size=128
            ).fit(

                sx,

                (sy == k).astype(int)

            )

        )

    ids = np.unique(

        np.concatenate([

            m.support_

            for m in models

        ])

    )

    coef = np.zeros(

        (10, len(ids)),

        np.float32

    )

    for k, m in enumerate(models):

        coef[

            k,

            np.searchsorted(
                ids,
                m.support_
            )

        ] = m.dual_coef_[0]

    a.update(

        sv=sx[ids],

        sv_coef=coef,

        sv_b=np.array(

            [
                m.intercept_[0]
                for m in models
            ],

            np.float32

        ),

        gamma=np.array(
            gamma,
            np.float32
        )

    )

    return a


def evaluate_logits(name, model, x, a):

    if name == 'cnn':

        return cnn_logits(
            model,
            x
        )

    return np.concatenate([

        logits28(
            name,
            b.astype(np.float32) / 255,
            a
        )

        for b in np.array_split(
            x,
            max(1, (len(x) + 127) // 128)
        )

    ])


def temperature(z, y):

    def nll(t):

        p = z / t

        return float(

            np.mean(

                logsumexp(
                    p,
                    axis=1
                )

                - p[
                    np.arange(len(y)),
                    y
                ]

            )

        )

    return float(

        minimize_scalar(

            nll,

            bounds=(.1, 10),

            method='bounded'

        ).x

    )


def evaluate(model, a, xv, yv, xt, yt):

    scores = {}

    metrics = {}

    for name in (
        'logistic',
        'svm',
        'cnn'
    ):

        z = evaluate_logits(
            name,
            model,
            xv,
            a
        )

        a['temp_' + name] = np.array(

            temperature(z, yv),

            np.float32

        )

        p = softmax(

            evaluate_logits(
                name,
                model,
                xt,
                a
            )

            / float(
                a['temp_' + name]
            )

        )

        scores[name] = p

        pred = p.argmax(1)

        metrics[name] = {

            'accuracy': float(

                accuracy_score(
                    yt,
                    pred
                )

            ),

            'macro_f1': float(

                f1_score(
                    yt,
                    pred,
                    average='macro'
                )

            )

        }

    decisions = [

        decide({

            k: v[i]

            for k, v in scores.items()

        })

        for i in range(len(yt))

    ]

    accept = np.array([

        d['accepted']

        for d in decisions

    ])

    pred = np.array([

        d['candidate']

        for d in decisions

    ])

    policy = {

        'coverage': float(
            accept.mean()
        ),

        'accepted': int(
            accept.sum()
        ),

        'accepted_accuracy': (

            float(
                (pred[accept] == yt[accept]).mean()
            )

            if accept.any()

            else None

        )

    }

    return metrics, policy


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--epochs',
        type=int,
        default=4
    )

    ap.add_argument(
        '--lr-samples',
        type=int,
        default=12000
    )

    ap.add_argument(
        '--svm-samples',
        type=int,
        default=4000
    )

    ap.add_argument(
        '--output',
        type=Path,
        default=Path('artifacts_mnist28')
    )

    args = ap.parse_args()

    if args.output.exists():

        raise SystemExit(
            'Output exists; choose another '
            '--output directory.'
        )

    if (
        min(
            args.lr_samples,
            args.svm_samples
        ) < 100

        or args.epochs < 1
    ):

        raise SystemExit(
            'Use at least 100 examples '
            'and one epoch.'
        )

    torch.manual_seed(42)

    torch.set_num_threads(2)

    x, y, xt, yt = get_data()

    tr, va = train_test_split(

        np.arange(len(y)),

        test_size=5000,

        stratify=y,

        random_state=42

    )

    model, a, history = train_cnn(

        x[tr],
        y[tr],

        x[va],
        y[va],

        args.epochs

    )

    a.update(

        fit_classical(

            x[tr],

            y[tr],

            args.lr_samples,

            args.svm_samples

        )

    )

    # Verify exported NumPy inference matches PyTorch.

    np.testing.assert_allclose(

        logits28(

            'cnn',

            x[va[:8]].astype(np.float32) / 255,

            a

        ),

        cnn_logits(
            model,
            x[va[:8]]
        ),

        rtol=1e-4,

        atol=1e-4

    )

    metrics, policy = evaluate(

        model,

        a,

        x[va],

        y[va],

        xt,

        yt

    )

    report = {

        'dataset': 'MNIST',

        'train': len(tr),

        'validation': len(va),

        'test': len(yt),

        'lr_original_train': min(
            args.lr_samples,
            len(tr)
        ),

        'svm_original_train': min(
            args.svm_samples,
            len(tr)
        ),

        'models': metrics,

        'rejection_policy': policy,

        'history': history,

        'scope': (
            'Official MNIST test split; '
            'not independent canvas handwriting.'
        )

    }

    out = args.output

    out.mkdir(parents=True)

    np.savez_compressed(
        out / 'weights.npz',
        **a
    )

    (out / 'report.json').write_text(

        json.dumps(
            report,
            indent=2
        ),

        encoding='utf-8'

    )

    hashes = {

        n: hashlib.sha256(
            (out / n).read_bytes()
        ).hexdigest()

        for n in (
            'weights.npz',
            'report.json'
        )

    }

    (out / 'manifest.json').write_text(

        json.dumps(
            {'sha256': hashes},
            indent=2
        ),

        encoding='utf-8'

    )

    print(
        json.dumps(report, indent=2),
        flush=True
    )

    print(
        'Saved:',
        out,
        flush=True
    )


if __name__ == '__main__':

    main()
