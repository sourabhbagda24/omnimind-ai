
"""Add 28x28 Vision Lab to OmniMind FastAPI."""

import os
import time

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)

from .app import app, SLOTS, STATIC

from .vision import decode_image

from .vision28 import (
    load_bundle,
    preprocess28,
    prob28,
    decide,
    NAMES
)


ART28 = Path(

    os.environ.get(

        'OMNI_MNIST_DIR',

        str(
            Path(__file__).resolve().parents[1]
            / 'artifacts_mnist28'
        )

    )

)


A28, REPORT28 = load_bundle(ART28)


class Vision28Request(BaseModel):

    model_config = ConfigDict(
        extra='forbid'
    )

    image: str = Field(
        max_length=1_000_000
    )


@app.get(
    '/vision28',
    include_in_schema=False
)
def vision28_page():

    return FileResponse(

        STATIC / 'vision28.html',

        headers={
            'Cache-Control': 'no-store'
        }

    )


@app.get('/api/vision28/benchmark')
def vision28_benchmark():

    return REPORT28


@app.post('/api/vision28/predict')
def vision28_predict(body: Vision28Request):

    if not SLOTS.acquire(blocking=False):

        raise HTTPException(
            429,
            'Inference busy; retry'
        )

    start = time.perf_counter()

    try:

        try:

            x = preprocess28(
                decode_image(body.image)
            )

        except ValueError as e:

            raise HTTPException(
                422,
                str(e)
            ) from e

        scores = {

            n: prob28(n, x, A28)[0]

            for n in NAMES

        }

        return {

            **decide(scores),

            'pixels': x.tolist(),

            'models': [

                {

                    'name': n,

                    'prediction': int(
                        p.argmax()
                    ),

                    'score': float(
                        p.max()
                    )

                }

                for n, p in scores.items()

            ],

            'latency_ms': round(

                (
                    time.perf_counter()
                    - start
                ) * 1000,

                2

            ),

            'warning': (
                'Scores are calibrated on MNIST '
                'validation, not guarantees on drawings.'
            )

        }

    finally:

        SLOTS.release()
