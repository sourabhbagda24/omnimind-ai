"""Verify the running full app in Chromium with real API responses."""
import argparse
import io
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright
from scripts.validate_local import equation_image, image_line

ROOT = Path(__file__).resolve().parents[1]


def fixture(labels, gap=18):
    """Compose a test line from official MNIST test glyphs."""
    with np.load(ROOT/'data'/'mnist.npz', allow_pickle=False) as dataset:
        images, targets = dataset['x_test'], dataset['y_test']
    stream = io.BytesIO()
    glyphs = [images[np.flatnonzero(targets == int(label))[0]] for label in labels if label.isdigit()]
    image = equation_image(*glyphs) if labels == '2+3' else image_line(glyphs, gap)
    image.save(stream, 'PNG')
    return {'name': f'mnist-{labels}.png', 'mimeType': 'image/png', 'buffer': stream.getvalue()}


def dashboard(page, base, checks, output):
    page.goto(base)
    expect(page.locator('#health')).to_contain_text('Real CPU models')
    expect(page.locator('#stats .metric').first).to_be_visible()
    page.screenshot(path=output/'overview.png', full_page=True)
    page.locator('[data-page="vision"]').click()
    page.locator('[aria-label="Held-out digit 7"]').click()
    page.locator('#predict').click()
    expect(page.locator('#pred-label-info')).to_contain_text('True label 7')
    expect(page.locator('#compare tbody tr')).to_have_count(6)
    page.screenshot(path=output/'vision.png', full_page=True)
    page.evaluate('() => window.scrollTo(0, 250)')
    offset = page.evaluate('() => window.scrollY')
    assert offset > 0
    page.locator('[data-page="vision"]').click()
    assert page.evaluate('() => window.scrollY') == offset
    page.locator('[aria-label="Held-out digit 3"]').click()
    expect(page.locator('#pred-label')).to_have_text('—')
    page.locator('#predict').click()
    expect(page.locator('#pred-label-info')).to_contain_text('True label 3')
    checks.append('Held-out digits 7 and 3 refresh predictions; clicking the active tab keeps scroll position')

    pending = []
    page.route('**/api/predict', lambda route: pending.append(route))
    page.locator('#predict').click()
    expect(page.locator('#result-status')).to_contain_text('Analyzing')
    page.locator('#clear').click()
    assert len(pending) == 1
    pending[0].fulfill(response=pending[0].fetch())
    page.unroute('**/api/predict')
    expect(page.locator('#predict')).to_be_enabled()
    expect(page.locator('#pred-label')).to_have_text('—')
    page.locator('#predict').click()
    expect(page.locator('#error')).to_contain_text('Choose a sample')
    checks.append('A delayed live prediction cannot replace a cleared input')

    page.locator('[data-page="reason"]').click()
    for a, b, total in ((7, 12, 19), (2, 3, 5)):
        page.locator('#a').fill(str(a))
        page.locator('#b').fill(str(b))
        expect(page.locator('#reason-output .response-card')).to_have_count(0)
        page.locator('#make-chart').click()
        expect(page.locator('#chart')).to_have_attribute('src', re.compile('^data:image/png'))
        expect(page.locator('#reason-output')).to_contain_text(f'Sum {total}')
    checks.append('Chart input changes remove the previous output and verify the new sum')
    page.screenshot(path=output/'reasoning.png', full_page=True)

    for nav, selector, count in (
        ('bench', '#bench-table tbody tr', 9),
        ('training', '#language-table tbody tr', 4),
        ('optimize', '#router-table tbody tr', 4),
        ('registry', '#files tbody tr', 6),
    ):
        page.locator(f'[data-page="{nav}"]').click()
        expect(page.locator(selector)).to_have_count(count)
    checks.append('Benchmark, Transformer training, optimization, RL and registry render')


def ocr(page, checks, output, handwriting=None):
    page.locator('aside a[href="/ocr"]').click()
    expect(page.locator('#ready')).to_contain_text('Digits')
    upload = page.locator('#upload')

    def recognize(digits, gap=18):
        upload.set_input_files(fixture(digits, gap))
        expect(page.locator('#status')).to_contain_text('Image ready')
        page.locator('#recognize').click()

    recognize('7')
    expect(page.locator('#candidate')).to_contain_text('7')
    recognize('04')
    expect(page.locator('#error')).to_contain_text('Multiple regions')
    expect(page.locator('#mode')).to_have_value('single')
    page.locator('#mode').select_option('multi')
    page.locator('#recognize').click()
    expect(page.locator('#digits .response-card')).to_have_count(2)
    expect(page.locator('#candidate')).to_contain_text('04')
    page.screenshot(path=output/'ocr.png', full_page=True)

    page.locator('#mode').select_option('sequence')
    recognize('42', -2)
    expect(page.locator('#status')).to_contain_text('Completed', timeout=45000)
    page.screenshot(path=output/'ocr-sequence.png', full_page=True)
    page.locator('#mode').select_option('equation')
    recognize('2+3')
    expect(page.locator('#expression')).to_have_value('2+3')
    page.locator('#calculate').click()
    expect(page.locator('#answer')).to_have_text('2+3 = 5')
    page.locator('#expression').fill('2+6*7')
    expect(page.locator('#answer')).to_be_empty()
    page.locator('#calculate').click()
    expect(page.locator('#answer')).to_have_text('2+6*7 = 44')
    page.screenshot(path=output/'ocr-equation.png', full_page=True)
    checks.append('Equation upload, review, calculation and recalculation work in the browser')
    upload.set_input_files({'name': 'broken.png', 'mimeType': 'image/png', 'buffer': b'corrupt'})
    expect(page.locator('#error')).to_contain_text('Image decoding failed')
    expect(page.locator('#decision')).to_have_text('—')
    page.locator('#clear').click()
    page.locator('#recognize').click()
    expect(page.locator('#error')).to_contain_text('Draw or upload')
    checks.append('MNIST uploads verify single, separated and connected modes, mode mismatch, corrupt file and reset')

    if handwriting:
        page.locator('#mode').select_option('text')
        upload.set_input_files(handwriting)
        expect(page.locator('#status')).to_contain_text('Image ready')
        with page.expect_response(lambda response: response.url.endswith('/api/ocr/recognize'), timeout=90000) as completed:
            page.locator('#recognize').click()
        response = completed.value
        (output/'handwriting_result.json').write_text(json.dumps({
            'http':response.status, 'file':handwriting.name, 'result':response.json(),
        }, indent=2), encoding='utf-8')
        expect(page.locator('#decision')).to_have_text('Review transcription', timeout=90000)
        expect(page.locator('#candidate')).not_to_contain_text('(empty)')
        page.screenshot(path=output/'ocr-handwriting.png', full_page=True)
        checks.append('A real handwriting sample produced a TrOCR transcription for review')


def realworld(page, base, checks, output, photo=None):
    page.goto(base+'/real-world')
    expect(page.locator('#taskTitle')).to_be_visible()
    page.locator('#tasks button').filter(has_text=re.compile('wine|tabular', re.I)).click()
    page.locator('#example').click()
    with page.expect_response(lambda r: r.url.endswith('/real-world/api/stream')) as streamed:
        page.locator('#run').click()
    assert 'application/x-ndjson' in streamed.value.headers['content-type']
    expect(page.locator('#answer')).to_contain_text('logistic', timeout=45000)
    page.screenshot(path=output/'wine.png', full_page=True)
    if photo:
        page.locator('#tasks button[data-task="photo"]').click()
        page.locator('#file').set_input_files({'name':'cifar-photo.png','mimeType':'image/png',
                                              'buffer':photo.read_bytes()})
        page.locator('#run').click()
        expect(page.locator('#answer')).to_contain_text('transfer:',timeout=45000)
        page.locator('summary').filter(has_text='Full result JSON').click()
        expect(page.locator('#raw')).to_contain_text('onnx_')
        page.screenshot(path=output/'photo.png',full_page=True)
        checks.append('A real CIFAR-10 image upload streams a cached ONNX classifier result')
    for path in ('/research-lab', '/cloud-lab'):
        page.locator(f'aside a[href="{path}"]').click()
        expect(page.locator('h1')).to_be_visible()
        page.goto(base+'/real-world')
    checks.append('Wine held-out prediction runs in the UI; research and cloud navigation render')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--handwriting', type=Path, help='Optional single-line handwriting fixture')
    parser.add_argument('--photo', type=Path, help='Optional real photo fixture for the ONNX classifier')
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip('/')
    checks, errors, requests = [], [], []
    status = 'FAIL'
    try:
        with sync_playwright() as pw:
            executable = os.getenv('CHROMIUM_PATH') or shutil.which('chromium')
            browser = pw.chromium.launch(headless=True, executable_path=executable)
            page = browser.new_page(viewport={'width':1366,'height':768})
            page.on('pageerror', lambda error: errors.append(str(error)))
            console_errors = []
            page.on('console', lambda msg: console_errors.append({'message':msg.text, **msg.location})
                    if msg.type == 'error' else None)
            page.on('response', lambda r: requests.append({'url': r.url, 'status': r.status})
                    if '/api/' in r.url or r.status >= 400 else None)
            try:
                dashboard(page, base, checks, output)
                ocr(page, checks, output, args.handwriting)
                realworld(page, base, checks, output, args.photo)
                phone = browser.new_page(viewport={'width':390,'height':844}, is_mobile=True, has_touch=True)
                for path in ('/', '/ocr', '/research-lab', '/cloud-lab', '/real-world'):
                    phone.goto(base+path)
                    expect(phone.locator('h1')).to_be_visible()
                    assert phone.evaluate('() => document.documentElement.scrollWidth <= innerWidth + 2'), path
                phone.screenshot(path=output/'mobile-real-world.png', full_page=True)
                checks.append('Five app pages fit the 390×844 viewport')
                expected_mismatches = [r for r in requests if r['status'] == 422
                                       and r['url'] == base+'/api/ocr/recognize']
                assert len(expected_mismatches) == 1, expected_mismatches
                errors.extend(item for item in console_errors if not (
                    'status of 422' in item['message'] and item.get('url') == base+'/api/ocr/recognize'))
                assert not errors, errors
                status = 'PASS'
            except Exception:
                page.screenshot(path=output/'failure.png', full_page=True)
                raise
            finally:
                browser.close()
    finally:
        (output/'browser_results.json').write_text(json.dumps({
            'status':status, 'checks':checks, 'errors':errors, 'api_responses':requests,
        }, indent=2), encoding='utf-8')
    print(f'{len(checks)} live browser checks passed')


if __name__ == '__main__':
    main()
