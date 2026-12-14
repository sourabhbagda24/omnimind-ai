
"""CPU-only classical ML robustness upgrade."""

import os

for key in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS'
):
    os.environ[key] = '2'

import argparse
import hashlib
import json
import shutil

from pathlib import Path

import numpy as np

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from omnimind.models import (
    logits,
    probabilities,
    adaptive
)

from research.train_vision import (
    calibrate,
    evaluate,
    latency
)

from research.upgrade_vision import (
    augment,
    read_npz
)


def accuracy(name, x, y, weights):

    return float(
        (
            logits(name, x, weights).argmax(1)
            == y
        ).mean()
    )


def fit_lr(x, y, c):

    model = LogisticRegression(
        C=c,
        max_iter=1000
    ).fit(x, y)

    return {
        'lr_w': model.coef_.astype(np.float32),
        'lr_b': model.intercept_.astype(np.float32)
    }


def fit_svm(x, y, c, gamma):

    models = [
        SVC(
            C=c,
            gamma=gamma
        ).fit(
            x,
            (y == j).astype(int)
        )
        for j in range(10)
    ]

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

    for j, model in enumerate(models):

        coef[
            j,
            np.searchsorted(
                ids,
                model.support_
            )
        ] = model.dual_coef_[0]

    return {
        'sv': x[ids].astype(np.float32),

        'sv_coef': coef,

        'sv_bias': np.asarray(
            [
                m.intercept_[0]
                for m in models
            ],
            np.float32
        ),

        'sv_gamma': np.array(
            gamma,
            np.float32
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--source',
        type=Path,
        default=Path('artifacts_cpu_v2')
    )

    parser.add_argument(
        '--output',
        type=Path,
        default=Path('artifacts_cpu_v3')
    )

    args = parser.parse_args()

    src = args.source
    out = args.output

    if out.exists():

        raise SystemExit(
            'Output exists. Choose another --output folder.'
        )

    manifest = json.loads(
        (src / 'manifest.json').read_text(
            encoding='utf-8'
        )
    )

    # Verify existing model artifacts.

    for name, digest in manifest['sha256'].items():

        actual = hashlib.sha256(
            (src / name).read_bytes()
        ).hexdigest()

        if actual != digest:

            raise RuntimeError(
                'Source checksum mismatch: ' + name
            )

    old = read_npz(src / 'vision.npz')

    a = old.copy()

    h = read_npz(src / 'heldout.npz')

    report = json.loads(
        (src / 'vision_report.json').read_text(
            encoding='utf-8'
        )
    )

    # Load original dataset and preserve splits.

    dataset = load_digits()

    x = (
        dataset.data / 16
    ).astype(np.float32)

    y = dataset.target.astype(int)

    tr, va, te = [
        h[k]
        for k in (
            'train_indices',
            'validation_indices',
            'source_indices'
        )
    ]

    assert not (
        set(tr) & set(va)
        or set(tr) & set(te)
        or set(va) & set(te)
    )

    np.testing.assert_array_equal(
        x[te].reshape(-1, 8, 8),
        h['images']
    )

    np.testing.assert_array_equal(
        y[te],
        h['labels']
    )

    print(
        'Preparing augmented data...',
        flush=True
    )

    # Train using different handwriting styles.

    xt = np.concatenate([
        x[tr],
        augment(x[tr], 101, 3)
    ])

    yt = np.tile(y[tr], 4)

    xv = augment(
        x[va],
        102,
        2
    )

    yv = np.tile(y[va], 2)

    info = {}

    # Hyperparameter search.

    for name, configs in [

        (
            'logistic',
            [(1,), (5,), (20,)]
        ),

        (
            'svm',
            [
                (4, .04),
                (8, .06),
                (16, .1)
            ]
        )

    ]:

        def score(weights):

            clean = accuracy(
                name,
                x[va],
                y[va],
                weights
            )

            shifted = accuracy(
                name,
                xv,
                yv,
                weights
            )

            return {
                'clean': clean,
                'shifted': shifted,
                'score': (clean + shifted) / 2
            }

        baseline = score(old)

        best = baseline
        chosen = 'original'

        trials = []

        for config in configs:

            print(
                'Training',
                name,
                config,
                flush=True
            )

            weights = (

                fit_lr(xt, yt, *config)

                if name == 'logistic'

                else fit_svm(xt, yt, *config)

            )

            result = score({
                **a,
                **weights
            })

            trials.append({
                'config': config,
                **result
            })

            if result['score'] > best['score']:

                a.update(weights)

                best = result
                chosen = config

        if chosen != 'original':

            calibrate(
                name,

                np.concatenate([
                    x[va],
                    xv
                ]),

                np.concatenate([
                    y[va],
                    yv
                ]),

                a
            )

        info[name] = {
            'chosen': chosen,
            'baseline_validation': baseline,
            'selected_validation': best,
            'trials': trials
        }

    print(
        'Evaluating held-out data...',
        flush=True
    )

    xs = augment(
        x[te],
        103,
        2
    )

    ys = np.tile(
        y[te],
        2
    )

    for name in info:

        info[name].update({

            'clean_before': accuracy(
                name, x[te], y[te], old
            ),

            'clean_after': accuracy(
                name, x[te], y[te], a
            ),

            'shifted_before': accuracy(
                name, xs, ys, old
            ),

            'shifted_after': accuracy(
                name, xs, ys, a
            )

        })

        report['models'][name] = evaluate(
            y[te],
            probabilities(
                name,
                x[te],
                a
            )
        )

        report['models'][name].update(

            latency(
                lambda u: probabilities(
                    name,
                    u,
                    a
                ),

                x[te]
            )

        )

        if name in report.get(
            'robustness', {}
        ).get('models', {}):

            report['robustness']['models'][name]['after'] = (
                info[name]['shifted_after']
            )

    # Re-evaluate DQN with updated SVM.
    # DQN weights remain unchanged.

    results = [
        adaptive(row, a)
        for row in x[te]
    ]

    probs = np.stack([
        r[0]
        for r in results
    ])

    costs = np.array([
        r[2]
        for r in results
    ])

    paths = {}

    for _, trace, _ in results:

        key = ' -> '.join(trace)

        paths[key] = (
            paths.get(key, 0) + 1
        )

    report['models']['adaptive'] = evaluate(
        y[te],
        probs
    )

    report['models']['adaptive'].update(

        latency(
            lambda u: adaptive(u, a),
            x[te]
        )

    )

    report['routing']['learned'] = {

        'mean_cost': float(
            costs.mean()
        ),

        'mean_reward': float(

            np.mean(

                np.where(
                    probs.argmax(1) == y[te],
                    1.,
                    -1.
                ) - costs

            )

        ),

        'paths': paths

    }

    report['classical_upgrade'] = {

        'source': str(src),

        'train_images': len(xt),

        'test_images': len(te),

        'synthetic_shift_images': len(xs),

        'models': info,

        'scope': (
            'Validation-selected; synthetic shifts '
            'are not independent real handwriting.'
        )

    }

    report.setdefault(
        'notes',
        []
    ).append(

        'Classical ML retrained with augmentation; '
        'DQN weights frozen and re-evaluated. '
        'Only updated-model latency remeasured; '
        'other results retain source measurements. '
        'Previously inspected test split is not '
        'independent external validation.'

    )

    # Save new model version.
    # Do not overwrite older models.

    out.mkdir(parents=True)

    for name in manifest['sha256']:

        if name not in (
            'vision.npz',
            'vision_report.json'
        ):

            shutil.copy2(
                src / name,
                out / name
            )

    np.savez_compressed(
        out / 'vision.npz',
        **a
    )

    (out / 'vision_report.json').write_text(

        json.dumps(
            report,
            indent=2
        ),

        encoding='utf-8'

    )

    manifest['release'] = (
        'CPU classical ML candidate v3'
    )

    manifest['sha256'] = {

        name: hashlib.sha256(
            (out / name).read_bytes()
        ).hexdigest()

        for name in manifest['sha256']

    }

    manifest['bytes'] = {

        name: (out / name).stat().st_size

        for name in manifest['sha256']

    }

    (out / 'manifest.json').write_text(

        json.dumps(
            manifest,
            indent=2
        ),

        encoding='utf-8'

    )

    print(

        json.dumps(
            report['classical_upgrade'],
            indent=2
        ),

        flush=True

    )

    print(
        'Saved:',
        out,
        flush=True
    )


if __name__ == '__main__':
    main()
