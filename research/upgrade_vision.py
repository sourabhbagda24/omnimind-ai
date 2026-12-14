
"""CPU robustness and distillation experiment."""

import os

for key in (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS'
):
    os.environ[key] = '2'

import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from scipy import ndimage
from sklearn.datasets import load_digits

from omnimind.vision import preprocess
from omnimind.models import (
    logits, probabilities, softmax, adaptive
)

from research.train_vision import (
    CNN, Student, arr, tensor, params,
    train_net, calibrate, train_router,
    evaluate, latency
)


def augment(x, seed, repeats):
    """Simulate variations of external handwriting."""

    rng = np.random.default_rng(seed)
    out = []

    for _ in range(repeats):
        for row in x:

            a = ndimage.zoom(
                row.reshape(8, 8), 8, order=1
            )

            a = ndimage.rotate(
                a,
                float(rng.uniform(-18, 18)),
                reshape=False,
                order=1
            )

            shear = float(rng.uniform(-.33, .33))

            a = ndimage.affine_transform(
                a,
                [[1, 0], [shear, 1]],
                offset=[0, -shear * 31.5],
                order=1
            )

            if rng.random() < .45:
                a = ndimage.maximum_filter(
                    a,
                    size=int(rng.integers(2, 6))
                )

            a = np.clip(
                (
                    np.clip(a, 0, 1)
                    - rng.uniform(0, .20)
                ) / .8,
                0, 1
            )

            im = Image.fromarray(
                np.uint8(
                    np.rint(255 * (1 - np.pad(a, 8)))
                )
            )

            try:
                p, _ = preprocess(im)
                out.append(p.reshape(-1))
            except ValueError:
                out.append(row)

    return np.asarray(out, np.float32)


def student_run(
    initial, teacher, x, y, xv, yv,
    temp, alpha, epochs
):
    """Train comparable student candidates."""

    model = Student()

    model.load_state_dict(
        copy.deepcopy(initial)
    )

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=.005,
        weight_decay=.001
    )

    xx = tensor(x)
    yy = torch.tensor(y, dtype=torch.long)
    vv = tensor(xv)

    with torch.no_grad():
        teacher_logits = teacher(xx)

    generator = torch.Generator().manual_seed(43)

    history = []
    best = (-1., None)

    for ep in range(epochs):

        model.train()
        losses = []

        for ids in torch.randperm(
            len(xx),
            generator=generator
        ).split(64):

            pred = model(xx[ids])

            ce = F.cross_entropy(
                pred, yy[ids]
            )

            kd = F.kl_div(
                F.log_softmax(pred / temp, 1),
                F.softmax(
                    teacher_logits[ids] / temp, 1
                ),
                reduction='batchmean'
            ) * temp ** 2

            loss = (
                (1 - alpha) * ce
                + alpha * kd
            )

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(
                float(loss.detach())
            )

        model.eval()

        with torch.no_grad():
            acc = float(
                (
                    model(vv).argmax(1).numpy()
                    == yv
                ).mean()
            )

        history.append({
            'epoch': ep + 1,
            'train_loss': float(np.mean(losses)),
            'validation_accuracy': acc
        })

        if acc > best[0]:
            best = (
                acc,
                copy.deepcopy(model.state_dict())
            )

    model.load_state_dict(best[1])
    model.eval()

    return model, history, best[0]


def read_npz(path):

    with np.load(
        path, allow_pickle=False
    ) as f:

        return {
            k: f[k]
            for k in f.files
        }


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        '--output',
        type=Path,
        default=Path('artifacts_cpu_v2')
    )

    ap.add_argument(
        '--epochs',
        type=int,
        default=25
    )

    ap.add_argument(
        '--router-episodes',
        type=int,
        default=3000
    )

    args = ap.parse_args()

    src = Path('artifacts')
    out = args.output

    if out.exists():
        raise SystemExit(
            'Output already exists; choose a new '
            '--output directory.'
        )

    if args.epochs < 1 or args.router_episodes < 100:
        raise SystemExit(
            'Use at least one epoch and 100 router episodes.'
        )

    start = time.perf_counter()

    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    a = read_npz(src / 'vision.npz')

    original = {
        k: v.copy()
        for k, v in a.items()
    }

    held = read_npz(src / 'heldout.npz')

    old = json.loads(
        (src / 'vision_report.json').read_text(
            encoding='utf-8'
        )
    )

    d = load_digits()

    x = (d.data / 16).astype(np.float32)
    y = d.target.astype(int)

    tr, va, te = (
        held[k]
        for k in (
            'train_indices',
            'validation_indices',
            'source_indices'
        )
    )

    assert not (
        set(tr) & set(va)
        or set(tr) & set(te)
        or set(va) & set(te)
    )

    np.testing.assert_array_equal(
        x[te].reshape(-1, 8, 8),
        held['images']
    )

    np.testing.assert_array_equal(
        y[te],
        held['labels']
    )

    print(
        'Preparing training and validation augmentations...',
        flush=True
    )

    xt = np.concatenate([
        x[tr],
        augment(x[tr], 101, 3)
    ])

    yt = np.tile(y[tr], 4)

    xv = np.concatenate([
        x[va],
        augment(x[va], 102, 2)
    ])

    yv = np.tile(y[va], 3)

    print(
        'Training augmented CNN...',
        flush=True
    )

    teacher = CNN()

    h1 = train_net(
        teacher,
        xt, yt,
        xv, yv,
        args.epochs,
        seed=42
    )

    old_val = float(
        (
            probabilities(
                'cnn', xv, original
            ).argmax(1) == yv
        ).mean()
    )

    new_val = max(
        h['validation_accuracy']
        for h in h1
    )

    if new_val < old_val:
        raise SystemExit(
            'Candidate CNN did not improve validation. '
            'Original artifacts retained.'
        )

    params(a, 'cnn_c1', teacher.c1)
    params(a, 'cnn_c2', teacher.c2)
    params(a, 'cnn_f', teacher.fc)

    print(
        'Comparing matched student distillation settings...',
        flush=True
    )

    torch.manual_seed(43)

    initial = Student().state_dict()

    control, hc, cv = student_run(
        initial,
        teacher,
        xt, yt,
        xv, yv,
        2., 0.,
        args.epochs
    )

    trials = []
    best = None

    for temp, alpha in [
        (2., .25),
        (2., .55),
        (4., .40)
    ]:

        m, hist, val = student_run(
            initial,
            teacher,
            xt, yt,
            xv, yv,
            temp, alpha,
            args.epochs
        )

        trials.append({
            'temperature': temp,
            'kd_weight': alpha,
            'validation_accuracy': val
        })

        if best is None or val > best[0]:
            best = (
                val, m, hist,
                temp, alpha
            )

    sv, student, hs, temp, alpha = best

    for k, layer in [
        (1, student.fc1),
        (2, student.fc2)
    ]:

        a[f's_w{k}'] = arr(layer.weight)
        a[f's_b{k}'] = arr(layer.bias)

        w = a[f's_w{k}']

        scale = np.maximum(
            np.max(np.abs(w), axis=1) / 127,
            1e-8
        ).astype(np.float32)

        a[f'q_w{k}'] = np.clip(
            np.rint(w / scale[:, None]),
            -127, 127
        ).astype(np.int8)

        a[f'q_s{k}'] = scale

    for name in [
        'cnn', 'student', 'int8'
    ]:

        calibrate(
            name, xv, yv, a
        )

    np.testing.assert_allclose(
        logits('cnn', x[va[:10]], a),
        arr(teacher(tensor(x[va[:10]]))),
        rtol=1e-4,
        atol=1e-4
    )

    np.testing.assert_allclose(
        logits('student', x[va[:10]], a),
        arr(student(tensor(x[va[:10]]))),
        rtol=1e-4,
        atol=1e-4
    )

    print(
        'Retraining adaptive DQN router on validation only...',
        flush=True
    )

    torch.manual_seed(44)

    hr = train_router(
        xv, yv, a, 44,
        args.router_episodes
    )

    print(
        'Evaluating original and shifted held-out images...',
        flush=True
    )

    xs = augment(x[te], 103, 2)
    ys = np.tile(y[te], 2)

    models = {}
    shifted = {}

    for name in [
        'logistic',
        'svm',
        'cnn',
        'student',
        'int8'
    ]:

        models[name] = evaluate(
            y[te],
            probabilities(name, x[te], a)
        )

        models[name].update(
            latency(
                lambda u: probabilities(name, u, a),
                x[te]
            )
        )

        shifted[name] = {

            'before': float(
                (
                    probabilities(
                        name, xs, original
                    ).argmax(1) == ys
                ).mean()
            ),

            'after': float(
                (
                    probabilities(
                        name, xs, a
                    ).argmax(1) == ys
                ).mean()
            )

        }

    models['random_forest'] = (
        old['models']['random_forest']
    )

    with torch.no_grad():

        models['undistilled_student'] = evaluate(
            y[te],
            softmax(
                arr(
                    control(tensor(x[te]))
                )
            )
        )

    pp = []
    costs = []
    paths = {}
    tp = []
    tc = []

    for row in x[te]:

        p, trace, cost = adaptive(row, a)

        pp.append(p)
        costs.append(cost)

        path = ' -> '.join(trace)

        paths[path] = (
            paths.get(path, 0) + 1
        )

        s = probabilities(
            'int8', row[None], a
        )[0]

        route = s.max() < .9

        tp.append(
            probabilities(
                'cnn', row[None], a
            )[0] if route else s
        )

        tc.append(
            .17 if route else .03
        )

    models['adaptive'] = evaluate(
        y[te],
        np.stack(pp)
    )

    models['adaptive'].update(
        latency(
            lambda u: adaptive(u, a),
            x[te]
        )
    )

    models['threshold_router'] = evaluate(
        y[te],
        np.stack(tp)
    )

    def reward(p, cost):

        return float(
            np.mean(
                np.where(
                    np.asarray(p).argmax(1) == y[te],
                    1, -1
                ) - np.asarray(cost)
            )
        )

    routing = {

        'learned': {
            'mean_cost': float(np.mean(costs)),
            'mean_reward': reward(pp, costs),
            'paths': paths
        },

        'threshold': {
            'mean_cost': float(np.mean(tc)),
            'mean_reward': reward(tp, tc)
        },

        'always_student': {
            'mean_cost': .03,
            'mean_reward': reward(
                probabilities('int8', x[te], a),
                .03
            )
        },

        'always_cnn': {
            'mean_cost': .17,
            'mean_reward': reward(
                probabilities('cnn', x[te], a),
                .17
            )
        }

    }

    fp = sum(
        a[k].nbytes
        for k in [
            's_w1', 's_b1',
            's_w2', 's_b2'
        ]
    )

    iq = sum(
        a[k].nbytes
        for k in [
            'q_w1', 'q_s1', 's_b1',
            'q_w2', 'q_s2', 's_b2'
        ]
    )

    report = copy.deepcopy(old)

    report.update(
        models=models,
        routing=routing,
        history={
            'cnn': h1,
            'distilled_student': hs,
            'undistilled_student': hc,
            'dqn': hr
        },
        training_seconds=time.perf_counter() - start
    )

    report['optimization'].update(
        fp32_parameter_bytes=fp,
        int8_parameter_bytes=iq,
        compression_ratio=fp / iq,
        accuracy_delta=(
            models['int8']['accuracy']
            - models['student']['accuracy']
        )
    )

    report['robustness'] = {

        'scope': (
            'Synthetic transformations of original held-out '
            'images, not independent real handwriting'
        ),

        'n': len(xs),
        'models': shifted,
        'cnn_mixed_validation_before': old_val,
        'cnn_mixed_validation_after': new_val

    }

    report['distillation_search'] = {

        'trials': trials,
        'chosen_temperature': temp,
        'chosen_kd_weight': alpha,
        'control_validation_accuracy': cv,
        'distilled_validation_accuracy': sv

    }

    report['notes'] = [

        'Original UCI partitions preserved; augmentation done '
        'after splitting. CNN and student selection use mixed '
        'validation only.',

        'RF is an unchanged historical comparison; latency '
        'for updated models measured on this machine.',

        'DQN costs are simulated. Distillation is not guaranteed '
        'to beat its matched control.',

        'Original held-out split has been inspected before; '
        'use a fresh external dataset for independent confirmation.'

    ]

    report['environment'] = {
        'torch': torch.__version__,
        'numpy': np.__version__,
        'threads': 2
    }

    out.mkdir(parents=True)

    for name in [

        'heldout.npz',
        'language.npz',
        'tiny_lora_adapters.npz',
        'language_report.json'

    ]:

        shutil.copy2(
            src / name,
            out / name
        )

    np.savez_compressed(
        out / 'vision.npz',
        **a
    )

    (out / 'vision_report.json').write_text(
        json.dumps(report, indent=2),
        encoding='utf-8'
    )

    files = [

        'vision.npz',
        'heldout.npz',
        'language.npz',
        'tiny_lora_adapters.npz',
        'vision_report.json',
        'language_report.json'

    ]

    manifest = {

        'release': 'OmniMind CPU vision candidate',

        'format': 'numeric NPZ and JSON',

        'sha256': {
            n: hashlib.sha256(
                (out / n).read_bytes()
            ).hexdigest()
            for n in files
        },

        'bytes': {
            n: (out / n).stat().st_size
            for n in files
        },

        'limitations': (
            'Checksums are not author signatures.'
        )

    }

    (out / 'manifest.json').write_text(
        json.dumps(manifest, indent=2),
        encoding='utf-8'
    )

    print(
        json.dumps({
            'output': str(out),
            'accuracy': {
                k: v['accuracy']
                for k, v in models.items()
            },
            'robustness': report['robustness'],
            'distillation': report['distillation_search'],
            'routing': routing
        }, indent=2),
        flush=True
    )

    print(
        'Original artifacts unchanged. '
        'Start with OMNI_ARTIFACT_DIR pointing to candidate.',
        flush=True
    )


if __name__ == '__main__':
    main()
