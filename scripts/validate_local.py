"""Re-evaluate bundled CPU weights and exercise model-backed localhost endpoints."""
import argparse
import base64
import io
import json
import platform
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from omnimind.models import MODELS, adaptive, probabilities
from omnimind.ocr_core import recognize_digits
from omnimind.vision import png_data
from omnimind.vision28 import load_bundle


def image_line(glyphs, gap=18):
    crops = []
    for glyph in glyphs:
        image = Image.fromarray(glyph)
        crop = image.crop(image.getbbox())
        crops.append(crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.LANCZOS))
    width = sum(crop.width for crop in crops) + gap * (len(crops) - 1)
    height = max(crop.height for crop in crops)
    line = Image.new('L', (width + 32, height + 32))
    left = 16
    for crop in crops:
        line.paste(crop, (left, 16 + (height - crop.height) // 2))
        left += crop.width + gap
    return line.point(lambda value: 255 - value).convert('RGB')


def equation_image(two, three):
    plus = Image.new('L', (28, 28))
    draw = ImageDraw.Draw(plus)
    draw.line((6, 14, 22, 14), fill=255, width=3)
    draw.line((14, 6, 14, 22), fill=255, width=3)
    return image_line([two, np.asarray(plus), three])


def cpu_validation():
    bundle = Path('artifacts_cpu_v3')
    with np.load(bundle/'vision.npz', allow_pickle=False) as data:
        weights = dict(data)
    with np.load(bundle/'heldout.npz', allow_pickle=False) as data:
        images, labels = data['images'], data['labels']
    rows = {}
    for name in MODELS:
        start = time.perf_counter()
        if name == 'adaptive':
            routed = [adaptive(image, weights) for image in images]
            scores = np.stack([prediction[0] for prediction in routed])
            costs = np.asarray([prediction[2] for prediction in routed])
        else:
            scores = probabilities(name, images, weights)
        correct = scores.argmax(axis=1) == labels
        rows[name] = {'accuracy':float(correct.mean()), 'batch_ms':(time.perf_counter()-start)*1000}
        if name == 'adaptive':
            rows[name]['simulated_mean_reward'] = float((np.where(correct, 1, -1)-costs).mean())
            rows[name]['simulated_mean_cost'] = float(costs.mean())
    for name, cost in (('int8', .03), ('cnn', .17)):
        rows[name]['simulated_mean_reward'] = 2*rows[name]['accuracy']-1-cost
    student = probabilities('int8', images, weights)
    cnn = probabilities('cnn', images, weights)
    # Match the original benchmark's single-stage confidence baseline.
    escalate = student.max(axis=1) < .9
    right = np.where(escalate, cnn.argmax(axis=1), student.argmax(axis=1)) == labels
    cost = np.where(escalate, .17, .03)
    rows['threshold_router'] = {'accuracy':float(right.mean()),
                                'simulated_mean_cost':float(cost.mean()),
                                'simulated_mean_reward':float((np.where(right, 1, -1)-cost).mean())}
    return {'dataset':'UCI load_digits held-out bundle', 'n':len(labels), 'models':rows}


def run(base, output, heavy=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'python':platform.python_version(), 'platform':platform.platform(),
              'cpu':platform.processor(), 'uci':cpu_validation(), 'http':{}}
    with np.load('data/mnist.npz', allow_pickle=False) as data:
        images, labels = data['x_test'], data['y_test']
    chosen = [int(np.flatnonzero(labels == label)[0]) for label in range(10)]
    rng = np.random.default_rng(42)
    sample = np.concatenate([rng.choice(np.flatnonzero(labels == label), 10, replace=False)
                             for label in range(10)])
    weights, _ = load_bundle('artifacts_mnist28')
    records = []
    rejected_layouts = 0
    for index in sample:
        start = time.perf_counter()
        try:
            result = recognize_digits(image_line([images[index]]), weights, 'single')
            correct, accepted = result['candidate'] == str(labels[index]), result['accepted']
        except ValueError:
            rejected_layouts += 1
            correct, accepted = False, False
        records.append((correct, accepted, (time.perf_counter()-start)*1000))
    accepted = [row for row in records if row[1]]
    report['mnist_ocr'] = {
        'dataset':'Official MNIST test, 10 seeded examples per class, image upload preprocessing',
        'n':len(records), 'candidate_accuracy':sum(row[0] for row in records)/len(records),
        'coverage':len(accepted)/len(records),
        'rejected_layouts':rejected_layouts,
        'accepted_accuracy':sum(row[0] for row in accepted)/len(accepted) if accepted else None,
        'p50_ms':float(np.median([row[2] for row in records])),
        'p95_ms':float(np.percentile([row[2] for row in records], 95)),
    }

    def request(label, path, body=None, expected=200, verify=None, timeout=90):
        body_data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base+path, data=body_data,
                                     headers={'Content-Type':'application/json'})
        start = time.perf_counter()
        try:
            try:
                response = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                data = json.load(response)
                ok = response.status == expected and (verify is None or verify(data))
                report['http'][label] = {'status':'PASS' if ok else 'FAIL', 'http':response.status,
                                         'elapsed_ms':round((time.perf_counter()-start)*1000, 2),
                                         'result':data}
        except (OSError, ValueError) as error:
            report['http'][label] = {'status':'FAIL', 'error':str(error)}
        print(label, report['http'][label]['status'], flush=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')

    def digits(text, gap=18):
        return png_data(image_line([images[chosen[int(label)]] for label in text], gap))

    request('health', '/api/health', verify=lambda row:row['status']=='ok')
    request('single', '/api/ocr/recognize', {'mode':'single','image':digits('7')},
            verify=lambda row:row['prediction']=='7')
    request('single_mode_mismatch', '/api/ocr/recognize', {'mode':'single','image':digits('04')},
            422, lambda row:'Multiple regions' in row['detail'])
    request('separated', '/api/ocr/recognize', {'mode':'multi','image':digits('04')},
            verify=lambda row:row['prediction']=='04')
    request('connected', '/api/ocr/recognize', {'mode':'sequence','image':digits('42', gap=-2)},
            verify=lambda row:row['candidate']=='42')
    equation = equation_image(images[chosen[2]], images[chosen[3]])
    request('equation', '/api/ocr/recognize', {'mode':'equation','image':png_data(equation)},
            verify=lambda row:row['candidate']=='2+3' and row['requires_confirmation'])
    request('calculate', '/api/ocr/calculate', {'expression':'2+6×7='}, verify=lambda row:row['exact']=='44')
    request('blank', '/api/ocr/recognize', {'mode':'single','image':png_data(Image.new('RGB',(48,48),'white'))}, 422)
    request('bad_image', '/api/ocr/recognize', {'mode':'single','image':'broken'}, 422)
    wine = json.loads(Path('artifacts_realworld/wine/report.json').read_text(encoding='utf-8'))
    request('wine', '/real-world/api/run', {'task':'wine','text':','.join(map(str,wine['example_features']))},
            verify=lambda row:row['result']['predictions']['logistic']['label']==wine['classes'][wine['example_label']])
    sample_text = 'The baseball team scored three runs in the ninth inning. Their pitcher struck out the batter.'
    request('news', '/real-world/api/run', {'task':'news','text':sample_text},
            verify=lambda row:row['result']['predictions']['tfidf_logistic']['label']=='rec.sport.baseball')

    if heavy:
        printed = Image.new('RGB',(800,120),'white')
        ImageDraw.Draw(printed).text((30,32), 'Invoice total 123 USD', fill='black',
                                    font=ImageFont.load_default(size=43))
        buffer = io.BytesIO()
        printed.save(buffer, 'PNG')
        request('rapidocr', '/real-world/api/run', {'task':'ocr','filename':'invoice.png',
                 'file':base64.b64encode(buffer.getvalue()).decode()},
                verify=lambda row:'123' in row['result']['text'])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--heavy', action='store_true', help='Also exercise bundled RapidOCR.')
    args = parser.parse_args()
    evidence = run(args.base_url.rstrip('/'), args.output, args.heavy)
    raise SystemExit(any(row['status']=='FAIL' for row in evidence['http'].values()))
