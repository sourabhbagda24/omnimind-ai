

'use strict';

const $ = id => document.getElementById(id);

const canvas = $('draw');

const ctx = canvas.getContext('2d');

const names = {

    logistic: 'Logistic regression',

    svm: 'RBF SVM',

    cnn: 'CNN'

};

const percent = n => n == null

    ? 'N/A'

    : (100 * n).toFixed(2) + '%';

let drawing = false;
let hasInk = false;
let revision = 0;
let uploaded = null;


function error(e) {

    $('error').hidden = false;

    $('error').textContent =
        e.message || String(e);

}


function invalidate() {

    revision++;

    $('decision').textContent = 'Waiting';

    $('status').textContent =
        'Run inference for current input.';

    $('models').replaceChildren();

    $('pixels')
        .getContext('2d')
        .clearRect(0, 0, 224, 224);

    $('error').hidden = true;

}


function clear() {

    drawing = false;
    hasInk = false;
    uploaded = null;

    invalidate();

    ctx.fillStyle = 'white';

    ctx.fillRect(0, 0, 280, 280);

}


clear();

$('clear').onclick = clear;


function point(e) {

    const r = canvas.getBoundingClientRect();

    return [

        (e.clientX - r.left) * 280 / r.width,

        (e.clientY - r.top) * 280 / r.height

    ];

}


canvas.onpointerdown = e => {

    if (uploaded) clear();

    invalidate();

    drawing = true;

    hasInk = true;

    canvas.setPointerCapture(e.pointerId);

    ctx.strokeStyle = '#111';

    ctx.fillStyle = '#111';

    ctx.lineWidth = 22;

    ctx.lineCap = 'round';

    ctx.lineJoin = 'round';

    const [x, y] = point(e);

    ctx.beginPath();

    ctx.arc(
        x, y,
        11,
        0,
        2 * Math.PI
    );

    ctx.fill();

    ctx.beginPath();

    ctx.moveTo(x, y);

};


canvas.onpointermove = e => {

    if (drawing) {

        ctx.lineTo(...point(e));

        ctx.stroke();

    }

};


for (const type of [

    'pointerup',

    'pointercancel',

    'lostpointercapture'

]) {

    canvas.addEventListener(
        type,
        () => drawing = false
    );

}


$('upload').onchange = async e => {

    const f = e.target.files[0];

    e.target.value = '';

    if (!f) return;

    try {

        if (

            f.size > 700000

            || ![

                'image/png',

                'image/jpeg',

                'image/webp'

            ].includes(f.type)

        ) {

            throw Error(
                'Choose PNG, JPEG or WebP below 700 KB.'
            );

        }

        clear();

        const rev = revision;

        const data = await new Promise(

            (resolve, reject) => {

                const r = new FileReader();

                r.onload = () => resolve(r.result);

                r.onerror = () => reject(
                    Error('Read failed')
                );

                r.readAsDataURL(f);

            }

        );

        const im = new Image();

        im.src = data;

        await im.decode();

        if (rev !== revision) return;

        const s = Math.min(

            280 / im.width,

            280 / im.height

        );

        ctx.drawImage(

            im,

            (280 - im.width * s) / 2,

            (280 - im.height * s) / 2,

            im.width * s,

            im.height * s

        );

        uploaded = data;

        hasInk = true;

    } catch (ex) {

        error(ex);

    }

};


async function api(path, body) {

    const r = await fetch(path, {

        cache: 'no-store',

        ...(body ? {

            method: 'POST',

            headers: {
                'Content-Type': 'application/json'
            },

            body: JSON.stringify(body)

        } : {})

    });

    const d = await r.json();

    if (!r.ok) {

        throw Error(

            typeof d.detail === 'string'

                ? d.detail

                : `HTTP ${r.status}`

        );

    }

    return d;

}


function row(target, values) {

    const tr = document.createElement('tr');

    for (const v of values) {

        const td = document.createElement('td');

        td.textContent = v;

        tr.append(td);

    }

    $(target).append(tr);

}


$('predict').onclick = async () => {

    if (!hasInk) {

        error(
            Error('Draw or upload a digit first.')
        );

        return;

    }

    invalidate();

    const rev = revision;

    $('predict').disabled = true;

    $('status').textContent = 'Analyzing...';

    try {

        const r = await api(

            '/api/vision28/predict',

            {

                image: uploaded
                    || canvas.toDataURL('image/png')

            }

        );

        if (rev !== revision) return;

        $('decision').textContent = r.accepted

            ? String(r.prediction)

            : 'Uncertain';

        $('status').textContent = (

            r.accepted

                ? 'CNN/SVM agreement'

                : 'Please redraw: '
                    + r.reasons.join('; ')

        ) + ' | ' + r.latency_ms + ' ms';

        const c = $('pixels').getContext('2d');

        r.pixels.forEach(

            (line, y) => line.forEach(

                (v, x) => {

                    const g = Math.round(
                        255 * (1 - v)
                    );

                    c.fillStyle =
                        `rgb(${g},${g},${g})`;

                    c.fillRect(
                        x * 8,
                        y * 8,
                        8,
                        8
                    );

                }

            )

        );

        r.models.forEach(

            m => row(

                'models',

                [

                    names[m.name],

                    m.prediction,

                    percent(m.score)

                ]

            )

        );

    } catch (e) {

        if (rev === revision) {

            error(e);

            $('status').textContent =
                'Prediction failed.';

        }

    } finally {

        $('predict').disabled = false;

    }

};


(async () => {

    try {

        const r = await api(
            '/api/vision28/benchmark'
        );

        $('scope').textContent =
            r.scope
            + ' Test images: '
            + r.test;

        Object.entries(r.models).forEach(

            ([n, m]) => row(

                'benchmark',

                [

                    names[n],

                    percent(m.accuracy),

                    m.macro_f1.toFixed(4)

                ]

            )

        );

        const p = r.rejection_policy;

        $('coverage').textContent =

            'Accepted coverage: '

            + percent(p.coverage)

            + ' | Accuracy on accepted images: '

            + percent(p.accepted_accuracy)

            + ' (' + p.accepted + ' accepted).';

    } catch (e) {

        error(e);

    }

})();
