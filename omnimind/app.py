
"""Read-only model serving API. Training is deliberately an offline operation."""

import hashlib
import json
import os
import threading
import time

from pathlib import Path
from typing import Literal

import numpy as np

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, ConfigDict, Field, model_validator

from starlette.types import ASGIApp, Scope, Receive, Send

from .models import MODELS, predict, occlusion
from .language import evaluate_text
from .vision import decode_image, preprocess, chart, png_data, read_chart


BASE = Path(__file__).resolve().parents[1]

ART = Path(
    os.getenv(
        'OMNI_ARTIFACT_DIR',
        str(BASE / 'artifacts')
    )
)

STATIC = BASE / 'omnimind' / 'static'


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {
            k: data[k]
            for k in data.files
        }


def load_json(name):
    return json.loads(
        (ART / name).read_text(encoding='utf-8')
    )


# Verify model artifacts

manifest = load_json('manifest.json')

expected_files = {
    'vision.npz',
    'heldout.npz',
    'language.npz',
    'tiny_lora_adapters.npz',
    'vision_report.json',
    'language_report.json'
}

if set(manifest['sha256']) != expected_files:
    raise RuntimeError('Incomplete artifact manifest')


for fname, digest in manifest['sha256'].items():

    if fname not in expected_files:
        raise RuntimeError(
            'Unexpected artifact in manifest'
        )

    if hashlib.sha256(
        (ART / fname).read_bytes()
    ).hexdigest() != digest:

        raise RuntimeError(
            'Artifact checksum mismatch: ' + fname
        )


# Load models and experimental evidence

A = load_npz(ART / 'vision.npz')
H = load_npz(ART / 'heldout.npz')
L = load_npz(ART / 'language.npz')

VREPORT = load_json('vision_report.json')
LREPORT = load_json('language_report.json')


LANG = {
    prefix: {
        k[len(prefix) + 1:]: v
        for k, v in L.items()
        if k.startswith(prefix + '_')
    }
    for prefix in ('base', 'tuned')
}


SLOTS = threading.BoundedSemaphore(2)

LOCK = threading.Lock()

STATS = {
    'requests': 0,
    'errors': 0,
    'inference_ms_sum': 0.0
}

START = time.monotonic()


# Request body protection

class BodyLimit:

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send
    ):

        if scope['type'] != 'http':
            return await self.app(
                scope,
                receive,
                send
            )

        limit = 1_100_000

        if scope['method'] in ('POST', 'PUT', 'PATCH'):

            raw = bytearray()

            while True:

                event = await receive()

                if event['type'] == 'http.disconnect':
                    return

                raw.extend(event.get('body', b''))

                if len(raw) > limit:

                    return await JSONResponse(
                        {'detail': 'Request body too large'},
                        413
                    )(
                        scope,
                        receive,
                        send
                    )

                if not event.get('more_body'):
                    break

            sent = False
            receive_original = receive

            async def replay2():

                nonlocal sent

                if not sent:

                    sent = True

                    return {
                        'type': 'http.request',
                        'body': bytes(raw),
                        'more_body': False
                    }

                return await receive_original()

            return await self.app(
                scope,
                replay2,
                send
            )

        return await self.app(
            scope,
            receive,
            send
        )


# FastAPI application

app = FastAPI(
    title='OmniMind AI',
    version='1.0.1',
    description=(
        'CPU-first research and visual numeracy serving API. '
        'Not a general-purpose vision model.'
    )
)

app.add_middleware(BodyLimit)


# Security headers and browser cache fix

@app.middleware('http')
async def headers(request: Request, call_next):

    response = await call_next(request)

    response.headers[
        'X-Content-Type-Options'
    ] = 'nosniff'

    response.headers[
        'X-Frame-Options'
    ] = 'DENY'

    response.headers[
        'Referrer-Policy'
    ] = 'no-referrer'

    response.headers[
        'Permissions-Policy'
    ] = 'camera=(), microphone=(), geolocation=()'

    if not request.url.path.startswith(
        ('/docs', '/redoc')
    ):

        response.headers[
            'Content-Security-Policy'
        ] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data: blob:; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "frame-ancestors 'none'; "
            "base-uri 'none'"
        )

    # Prevent stale JavaScript, HTML and API results.

    if (
        request.url.path == '/'
        or request.url.path.startswith(
            ('/api/', '/static/')
        )
    ):

        response.headers['Cache-Control'] = 'no-store'

    return response


app.mount(
    '/static',
    StaticFiles(directory=STATIC),
    name='static'
)


# Web application

@app.get('/', include_in_schema=False)
def index():

    return FileResponse(
        STATIC / 'index.html'
    )


@app.get('/favicon.ico', include_in_schema=False)
def favicon():
    return FileResponse(STATIC / 'icon.svg', media_type='image/svg+xml')


@app.get('/api/workspaces')
def workspaces():
    optional = {'/ocr', '/research-lab', '/cloud-lab'}
    return sorted(optional.intersection(getattr(route, 'path', '') for route in app.routes))


# Health endpoint

@app.get('/api/health')
def health():

    return {
        'status': 'ok',
        'version': '1.0.1',
        'mode': 'real_cpu_models',
        'uptime_seconds': round(
            time.monotonic() - START,
            1
        ),
        'training_enabled': False,
        'external_gpu_training': 'not_run'
    }


# Live process metrics

@app.get('/api/metrics')
def metrics():

    with LOCK:

        return {
            **STATS,
            'mean_inference_ms': (
                STATS['inference_ms_sum']
                / max(1, STATS['requests'])
            ),
            'scope': 'this process, resets on restart'
        }


# Benchmark results

@app.get('/api/benchmark')
def benchmark():

    return {
        'vision': VREPORT,
        'language': LREPORT,
        'source': (
            'bundled actual research run; not live metrics'
        )
    }


# Model registry

@app.get('/api/registry')
def registry():

    return {
        'manifest': manifest,
        'models': list(MODELS),
        'external': [

            {
                'model': 'Qwen/Qwen2.5-0.5B-Instruct',
                'status': (
                    'training recipe included, not executed'
                )
            },

            {
                'model': (
                    'HuggingFaceTB/SmolVLM-256M-Instruct'
                ),
                'status': (
                    'training recipe included, not executed'
                )
            }

        ]
    }


# Held-out dataset samples

@app.get('/api/examples')
def examples(

    label: int | None = Query(
        default=None,
        ge=0,
        le=9
    ),

    limit: int = Query(
        default=12,
        ge=1,
        le=30
    )

):

    ids = (
        np.arange(len(H['labels']))
        if label is None
        else np.where(H['labels'] == label)[0]
    )

    if label is None:

        ids = (
            np.array([
                np.where(H['labels'] == i)[0][0]
                for i in range(10)
            ])
            if limit <= 10
            else ids
        )

    return {

        'examples': [

            {
                'id': int(i),
                'label': int(H['labels'][i]),
                'pixels': H['images'][i].tolist()
            }

            for i in ids[:limit]

        ],

        'split': 'heldout_test'

    }


# Request validation

class PredictRequest(BaseModel):

    model_config = ConfigDict(
        extra='forbid',
        allow_inf_nan=False
    )

    sample_id: int | None = Field(
        default=None,
        ge=0,
        le=10000
    )

    pixels: list[float] | None = Field(
        default=None,
        min_length=64,
        max_length=64
    )

    image: str | None = Field(
        default=None,
        max_length=1_000_000
    )

    model: Literal[
        'logistic',
        'svm',
        'cnn',
        'student',
        'int8',
        'random_forest',
        'adaptive'
    ] = 'adaptive'

    explain: bool = True

    @model_validator(mode='after')
    def check(self):

        if sum(
            v is not None
            for v in (
                self.sample_id,
                self.pixels,
                self.image
            )
        ) != 1:

            raise ValueError(
                'Provide exactly one sample, pixels or image'
            )

        if self.pixels is not None:

            if any(
                not 0 <= v <= 1
                for v in self.pixels
            ):

                raise ValueError(
                    'Pixels must be within [0,1]'
                )

        return self


class ReasonRequest(BaseModel):

    model_config = ConfigDict(
        extra='forbid'
    )

    a: int = Field(
        ge=0,
        le=19,
        strict=True
    )

    b: int = Field(
        ge=0,
        le=19,
        strict=True
    )

    task: Literal[
        'sum',
        'max',
        'parity',
        'report'
    ] = 'report'


class ChartRequest(BaseModel):

    model_config = ConfigDict(
        extra='forbid'
    )

    image: str = Field(
        max_length=1_000_000
    )

    task: Literal[
        'sum',
        'max',
        'parity',
        'report'
    ] = 'report'


# Transformer and verified reasoning

def reason_result(a, b, task):

    return {

        'inputs': [a, b],

        'task': task,

        'base': evaluate_text(
            task,
            a,
            b,
            LANG['base']
        ),

        'adapted': evaluate_text(
            task,
            a,
            b,
            LANG['tuned']
        ),

        'verified': {

            'sum': a + b,

            'largest': max(a, b),

            'parity': (
                'even'
                if (a + b) % 2 == 0
                else 'odd'
            )

        },

        'scope': (
            'tiny synthetic-task Transformer; '
            'verified arithmetic is deterministic, '
            'not an LLM output'
        )

    }


# Text-only reasoning

@app.post('/api/reason')
def reason(body: ReasonRequest):

    if not SLOTS.acquire(blocking=False):

        raise HTTPException(
            429,
            'Inference busy; retry'
        )

    try:

        return reason_result(
            body.a,
            body.b,
            body.task
        )

    finally:

        SLOTS.release()


# Generate chart using current numeric values

@app.get('/api/chart/example')
def chart_example(

    a: int = Query(
        ge=0,
        le=19,
        default=7
    ),

    b: int = Query(
        ge=0,
        le=19,
        default=12
    )

):

    return {

        'image': png_data(
            chart(a, b)
        ),

        'scope': 'synthetic exact-template chart'

    }


# Analyze generated or uploaded chart

@app.post('/api/chart/reason')
def chart_reason(body: ChartRequest):

    if not SLOTS.acquire(blocking=False):

        raise HTTPException(
            429,
            'Inference busy; retry'
        )

    try:

        try:

            a, b = read_chart(
                decode_image(body.image)
            )

        except ValueError as e:

            raise HTTPException(
                422,
                str(e)
            ) from e

        return reason_result(
            a,
            b,
            body.task
        )

    finally:

        SLOTS.release()


# Classical ML, deep learning and adaptive routing inference

@app.post('/api/predict')
def inference(body: PredictRequest):

    if not SLOTS.acquire(blocking=False):

        raise HTTPException(
            429,
            'Inference busy; retry'
        )

    start = time.perf_counter()
    error = False

    try:

        label = None
        info = {}

        # Use an original held-out sample.

        if body.sample_id is not None:

            if body.sample_id >= len(H['labels']):

                raise HTTPException(
                    404,
                    'Sample not found'
                )

            x = H['images'][body.sample_id]

            label = int(
                H['labels'][body.sample_id]
            )

            source = 'heldout_test'

        # Use raw normalized model pixels.

        elif body.pixels is not None:

            x = np.asarray(
                body.pixels,
                np.float32
            ).reshape(8, 8)

            source = 'raw_pixels'

        # Process uploaded images or hand drawings.

        else:

            try:

                x, info = preprocess(
                    decode_image(body.image)
                )

            except ValueError as e:

                raise HTTPException(
                    422,
                    str(e)
                ) from e

            source = 'external_image'

        # Reject blank images.

        if float(x.max()) < .05:

            raise HTTPException(
                422,
                'Blank input'
            )

        # Run selected model.

        if body.model == 'random_forest' and 'rf_roots' not in A:
            raise HTTPException(503, 'This bundle does not contain Random Forest serving weights.')

        p, path, cost = predict(
            body.model,
            x,
            A
        )

        prediction = int(p.argmax())

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        comparisons = []

        # Compare all supported serving models.

        for name in MODELS:

            q, trace, _ = predict(
                name,
                x,
                A
            )

            comparisons.append({

                'model': name,

                'prediction': int(
                    q.argmax()
                ),

                'confidence': float(
                    q.max()
                ),

                'route': trace

            })

        # Explain prediction using occlusion attribution.

        heat = (
            occlusion(
                path[-1],
                x,
                A,
                prediction
            )
            if body.explain
            else None
        )

        return {

            'prediction': prediction,

            'confidence': float(
                p.max()
            ),

            'probabilities': p.tolist(),

            'model': body.model,

            'route': path,

            'normalized_route_cost': cost,

            'pixels': x.tolist(),

            'occlusion': heat,

            'explanation_model': (
                path[-1]
                if body.explain
                else None
            ),

            'label': label,

            'source': source,

            'preprocessing': info,

            'comparisons': comparisons,

            'model_latency_ms': elapsed,

            'warning': (
                'Confidence is a model score, not a guarantee. '
                'Only the original held-out digit distribution '
                'was benchmarked.'
            )

        }

    except Exception:

        error = True
        raise

    finally:

        with LOCK:

            STATS['requests'] += 1

            STATS['errors'] += int(error)

            STATS['inference_ms_sum'] += (
                time.perf_counter() - start
            ) * 1000

        SLOTS.release()
