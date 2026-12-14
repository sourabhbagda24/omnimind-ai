
'use strict';

const $ = id => document.getElementById(id);

const el = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
};

let evidence, registry, selectedSample = null,
    chartData = null, drawing = false, hasInk = false;

const pct = n => `${(n * 100).toFixed(2)}%`;

const names = {
    logistic: 'Logistic regression',
    svm: 'RBF SVM',
    cnn: 'CNN teacher',
    student: 'Distilled student',
    int8: 'INT8 student',
    adaptive: 'DQN adaptive router',
    random_forest: 'Random forest',
    undistilled_student: 'Undistilled student',
    threshold_router: 'Threshold router'
};

function err(e) {
    $('error').hidden = false;
    $('error').textContent = e.message || String(e);
}

function clearErr() {
    $('error').hidden = true;
}

async function api(path, body) {
    const opt = body === undefined ? {} : {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
    };

    const r = await fetch(path, {
        ...opt,
        cache: 'no-store'
    });

    const data = await r.json();

    if (!r.ok) {
        const d = data.detail;
        throw Error(
            typeof d === 'string' ? d :
            Array.isArray(d) ? d.map(v => v.msg).join('; ') :
            `HTTP ${r.status}`
        );
    }

    return data;
}

function metric(label, value, note) {
    const d = el('div', undefined, 'metric');
    d.append(
        el('span', label),
        el('strong', value),
        el('small', note)
    );
    return d;
}

function setMetrics(id, items) {
    $(id).replaceChildren(...items.map(x => metric(...x)));
}

function table(id, headers, rows) {
    const t = el('table');
    const head = el('thead');
    const hr = el('tr');

    headers.forEach(h => hr.append(el('th', h)));
    head.append(hr);
    t.append(head);

    const body = el('tbody');

    rows.forEach(row => {
        const tr = el('tr');
        row.forEach(c => tr.append(el('td', String(c))));
        body.append(tr);
    });

    t.append(body);
    $(id).replaceChildren(t);
}

function bars(id, rows, scale, format) {
    const root = $(id);
    root.replaceChildren();

    rows.forEach(([label, value]) => {
        const row = el('div', undefined, 'bar-row');
        const track = el('div', undefined, 'bar-track');
        const fill = el('div', undefined, 'bar-fill');

        fill.style.width =
            `${Math.max(0, Math.min(100, value / scale * 100))}%`;

        track.append(fill);

        row.append(
            el('span', label),
            track,
            el('span', format(value), 'bar-val')
        );

        root.append(row);
    });
}

function drawGrid(c, pixels, heat = false) {
    const ctx = c.getContext('2d');
    const s = c.width / 8;

    ctx.clearRect(0, 0, c.width, c.height);

    const max = heat
        ? Math.max(.000001, ...pixels.flat().map(Math.abs))
        : 1;

    for (let y = 0; y < 8; y++) {
        for (let x = 0; x < 8; x++) {
            const v = pixels[y][x];

            if (heat) {
                const a = Math.abs(v) / max;

                ctx.fillStyle = v >= 0
                    ? `rgb(${Math.round(24+231*a)},${Math.round(30+60*a)},${Math.round(46+24*a)})`
                    : `rgb(${Math.round(24+25*a)},${Math.round(30+110*a)},${Math.round(46+205*a)})`;
            } else {
                const n = Math.round(255 * (1 - v));
                ctx.fillStyle = `rgb(${n},${n},${n})`;
            }

            ctx.fillRect(x*s, y*s, s+.2, s+.2);
        }
    }
}

function plot(id, series, label) {
    const c = $(id);
    const ctx = c.getContext('2d');
    const w = c.width;
    const h = c.height;

    ctx.clearRect(0, 0, w, h);

    const min = Math.min(...series);
    const max = Math.max(...series);
    const lo = min === max ? min - 1 : min;
    const hi = min === max ? max + 1 : max;

    const left = 64, right = w - 16;
    const top = 18, bottom = h - 34;

    ctx.font = '12px Segoe UI';
    ctx.fillStyle = '#8ea2bc';

    for (let i = 0; i < 5; i++) {
        const y = top + (bottom-top)*i/4;

        ctx.strokeStyle = '#26374d';
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(right, y);
        ctx.stroke();

        ctx.fillText(
            (hi-(hi-lo)*i/4).toFixed(3),
            5, y+4
        );
    }

    ctx.strokeStyle = '#55d9ce';
    ctx.lineWidth = 2;
    ctx.beginPath();

    series.forEach((v, i) => {
        const x = left+(right-left)*i/Math.max(1,series.length-1);
        const y = bottom-(v-lo)/(hi-lo)*(bottom-top);

        if (i === 0) ctx.moveTo(x,y);
        else ctx.lineTo(x,y);
    });

    ctx.stroke();
    ctx.fillStyle = '#8ea2bc';

    ctx.fillText('1',left,bottom+20);
    ctx.fillText(
        `${label} ${series.length}`,
        Math.max(left,right-90),
        bottom+20
    );
}

const pageNames = {
    overview: 'Overview',
    vision: 'Vision playground',
    reason: 'Multimodal reasoning',
    bench: 'Benchmark arena',
    training: 'Training & fine-tuning',
    optimize: 'Optimization & RL',
    registry: 'Model registry'
};

function goto(page) {
    if (!(page in pageNames)) return;
    if (!$(page).hidden) return;

    document.querySelectorAll('.page').forEach(n => {
        n.hidden = n.id !== page;
    });

    document.querySelectorAll('[data-page]').forEach(n => {
        n.classList.toggle('active', n.dataset.page === page);
        n.setAttribute(
            'aria-current',
            n.dataset.page === page ? 'page' : 'false'
        );
    });

    $('title').textContent = pageNames[page];
    $('crumb').textContent = pageNames[page].toUpperCase();

    window.scrollTo(0,0);
}

document.querySelectorAll('[data-page],[data-go]').forEach(n => {
    n.addEventListener('click', () => {
        goto(n.dataset.page || n.dataset.go);
    });
});

function refreshMatrix() {
    const m = evidence.vision.models[
        $('matrix-model').value
    ].confusion_matrix;

    const grid = el('div', undefined, 'matrix-grid');
    const max = Math.max(...m.flat());

    grid.append(el('div','T/P','matrix-head'));

    for (let j = 0; j < 10; j++) {
        grid.append(el('div',j,'matrix-head'));
    }

    for (let i = 0; i < 10; i++) {
        grid.append(el('div',i,'matrix-head'));

        for (let j = 0; j < 10; j++) {
            const v = m[i][j];
            const cell = el('div',v);

            cell.style.background = i === j
                ? `rgba(49,171,153,${.12+.74*v/max})`
                : `rgba(241,128,110,${.06+.75*v/max})`;

            cell.title = `True ${i}, predicted ${j}: ${v}`;

            grid.append(cell);
        }
    }

    $('matrix').replaceChildren(grid);
}

function populate() {
    if (evidence.vision.models.random_forest?.serving) {
        $('model').append(new Option(names.random_forest, 'random_forest'));
    }
    const v = evidence.vision;
    const l = evidence.language;
    const m = v.models;
    const o = v.optimization;

    setMetrics('stats', [
        ['Real held-out images',v.split.test,'UCI digits test split'],
        ['CNN accuracy',pct(m.cnn.accuracy),'Actual held-out score'],
        ['Tiny transformer',l.architecture.base_parameters.toLocaleString(),'Trained from scratch'],
        ['INT8 compression',`${o.compression_ratio.toFixed(2)}×`,'Student parameter bytes']
    ]);

    const scope = [
        ['Classical ML / neural models','Trained'],
        ['Computer vision / chart extraction','Working'],
        ['Tiny Transformer / LoRA','Trained'],
        ['Reinforcement learning / DQN','Trained'],
        ['Quantization / distillation','Measured'],
        ['General LLM / VLM fine-tuning','Cloud recipes only']
    ];

    $('scope').replaceChildren(...scope.map(([a,b]) => {
        const r = el('div',undefined,'scope-item');

        r.append(
            el('span',a),
            el('span',b,b.includes('only')?'pending-text':'')
        );

        return r;
    }));

    bars(
        'accuracy',
        Object.entries(m).map(([k,d]) => [names[k]||k,d.accuracy]),
        1,
        pct
    );

    const times = Object.entries(m)
        .filter(([,d]) => d.p95_ms !== undefined)
        .map(([k,d]) => [names[k]||k,d.p95_ms]);

    bars(
        'latency',
        times,
        Math.max(...times.map(x=>x[1])),
        n=>`${n.toFixed(3)} ms`
    );

    table(
        'bench-table',
        ['Model','Accuracy','Macro F1','Log loss','P50 (ms)','P95 (ms)'],
        Object.entries(m).map(([k,d]) => [
            names[k]||k,
            pct(d.accuracy),
            d.macro_f1.toFixed(4),
            d.nll.toFixed(4),
            d.p50_ms?.toFixed(3)??'—',
            d.p95_ms?.toFixed(3)??'—'
        ])
    );

    refreshMatrix();

    setMetrics('training-stats', [
        ['Vision train split',v.split.train,'Original image records'],
        ['Validation split',v.split.validation,'Calibration & router learning'],
        ['LoRA parameters',l.architecture.adapter_parameters.toLocaleString(),`Rank ${l.architecture.rank} · frozen base`],
        ['Text test pairs',l.split.test_pairs,'Unordered pair-disjoint']
    ]);

    plot('cnn-loss',v.history.cnn.map(x=>x.train_loss),'epoch');
    plot('lora-loss',l.history.lora.map(x=>x.loss),'epoch');

    table(
        'language-table',
        ['Task','Base exact match','Adapted exact match','Held-out pairs'],
        Object.keys(l.before).map(k=>[
            k,
            pct(l.before[k].exact_match),
            pct(l.after[k].exact_match),
            l.before[k].n
        ])
    );

    table('quant',
        ['Model','Parameter bytes','Accuracy','P95 ms'],
        [
            [
                'FP32',
                o.fp32_parameter_bytes.toLocaleString(),
                pct(m.student.accuracy),
                m.student.p95_ms.toFixed(3)
            ],
            [
                'INT8',
                o.int8_parameter_bytes.toLocaleString(),
                pct(m.int8.accuracy),
                m.int8.p95_ms.toFixed(3)
            ]
        ]
    );

    table(
        'distill',
        ['Model','Accuracy','Macro F1'],
        ['cnn','student','undistilled_student'].map(k=>[
            names[k],
            pct(m[k].accuracy),
            m[k].macro_f1.toFixed(4)
        ])
    );

    plot(
        'rl-chart',
        v.history.dqn.map(x=>x.mean_reward),
        '100 episodes ×'
    );

    table(
        'router-table',
        ['Policy','Mean reward','Mean normalized cost','Accuracy'],
        Object.entries(v.routing).map(([k,d])=>[
            k,
            d.mean_reward.toFixed(4),
            d.mean_cost.toFixed(4),
            pct(m[{
                learned:'adaptive',
                threshold:'threshold_router',
                always_student:'int8',
                always_cnn:'cnn'
            }[k]].accuracy)
        ])
    );

    table(
        'files',
        ['Artifact','Bytes','SHA-256 prefix'],
        Object.entries(registry.manifest.sha256).map(([k,h])=>[
            k,
            registry.manifest.bytes[k].toLocaleString(),
            h.slice(0,24)+'…'
        ])
    );
}

async function telemetry() {
    const m = await api('/api/metrics');

    setMetrics('telemetry', [
        ['Prediction requests',m.requests,'Current process'],
        ['Errors',m.errors,'Prediction errors'],
        ['Mean request compute',`${m.mean_inference_ms.toFixed(2)} ms`,'Excludes network'],
        ['Runtime','CPU','No GPU needed']
    ]);
}

$('refresh').addEventListener('click', async () => {
    clearErr();
    $('refresh').disabled = true;
    try {
        await telemetry();
    } catch (error) {
        err(error);
    } finally {
        $('refresh').disabled = false;
    }
});

$('matrix-model').addEventListener('change',()=>{
    if(evidence) refreshMatrix();
});

function download(name,data,type) {
    const blob = new Blob([data],{type});
    const url = URL.createObjectURL(blob);
    const a = el('a');

    a.href = url;
    a.download = name;

    document.body.append(a);
    a.click();
    a.remove();

    setTimeout(()=>URL.revokeObjectURL(url),1000);
}

$('download-results').addEventListener('click',()=>{
    if(evidence) {
        download(
            'omnimind-benchmark.json',
            JSON.stringify(evidence,null,2),
            'application/json'
        );
    }
});

const draw = $('draw');
const ctx = draw.getContext('2d');
let uploadData = null;
let visionRevision = 0;

function invalidateVision() {
    visionRevision++;
    clearErr();
    $('pred-label').textContent = '—';
    for (const id of ['pred-conf', 'pred-label-info', 'result-status', 'heatnote']) {
        $(id).textContent = '';
    }
    for (const id of ['route', 'probs', 'compare']) $(id).replaceChildren();
    for (const id of ['pixels', 'heat']) {
        const preview = $(id);
        preview.getContext('2d').clearRect(0, 0, preview.width, preview.height);
    }
}

function blank() {
    invalidateVision();
    ctx.fillStyle = '#fff';
    ctx.fillRect(0,0,draw.width,draw.height);

    selectedSample = null;
    uploadData = null;
    drawing = false;
    hasInk = false;

    $('source').textContent = 'Draw a digit';

    document.querySelectorAll('.samples button').forEach(n=>{
        n.classList.remove('selected');
    });
}

blank();

$('clear').addEventListener('click',blank);

function coords(e) {
    const r = draw.getBoundingClientRect();

    return [
        (e.clientX-r.left)*draw.width/r.width,
        (e.clientY-r.top)*draw.height/r.height
    ];
}

draw.addEventListener('pointerdown',e=>{
    if(selectedSample!==null || uploadData) blank();
    else invalidateVision();

    drawing = true;
    hasInk = true;

    draw.setPointerCapture(e.pointerId);

    ctx.strokeStyle = '#111';
    ctx.fillStyle = '#111';
    ctx.lineWidth = 27;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const [x,y] = coords(e);

    ctx.beginPath();
    ctx.arc(x,y,13.5,0,Math.PI*2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(x,y);

    $('source').textContent = 'Hand-drawn input';
});

draw.addEventListener('pointermove',e=>{
    if(drawing) {
        const [x,y] = coords(e);
        ctx.lineTo(x,y);
        ctx.stroke();
    }
});

['pointerup','pointercancel','lostpointercapture'].forEach(k=>{
    draw.addEventListener(k,()=>drawing=false);
});

async function readFile(file) {
    if(!file || file.size>700000) {
        throw Error('Choose an image below 700 KB.');
    }

    if(!['image/png','image/jpeg','image/webp'].includes(file.type)) {
        throw Error('Choose PNG, JPEG or WebP.');
    }

    return await new Promise((resolve,reject)=>{
        const r = new FileReader();

        r.onload = ()=>resolve(r.result);
        r.onerror = ()=>reject(Error('Could not read image'));

        r.readAsDataURL(file);
    });
}

$('upload').addEventListener('change',async e=>{
    const file = e.target.files[0];
    e.target.value = '';
    if (!file) return;
    blank();
    const revision = visionRevision;

    try {
        const data = await readFile(file);
        const im = new Image();
        im.src = data;
        await im.decode();
        if (revision !== visionRevision) return;
        if (im.width * im.height > 1048576) throw Error('Image exceeds 1,048,576 pixels. Crop it first.');

        uploadData = data;
        hasInk = true;
        const s = Math.min(draw.width / im.width, draw.height / im.height);
        ctx.drawImage(im, (draw.width - im.width*s)/2, (draw.height - im.height*s)/2,
                      im.width*s, im.height*s);
        $('source').textContent = 'Uploaded image';

    } catch(ex) {
        if (revision === visionRevision) err(ex);
    }
});

$('model').addEventListener('change', invalidateVision);

async function loadSamples() {
    const revision = visionRevision;
    const {examples} = await api('/api/examples?limit=10');
    const root = $('samples');

    root.replaceChildren();

    examples.forEach(s=>{
        const btn = el('button');
        const c = el('canvas');

        c.width = c.height = 40;

        drawGrid(c,s.pixels);

        btn.append(c,el('span',String(s.label)));

        btn.setAttribute(
            'aria-label',
            `Held-out digit ${s.label}`
        );

        btn.addEventListener('click',()=>{
            blank();

            selectedSample = s.id;
            hasInk = true;

            drawGrid(draw,s.pixels);

            $('source').textContent =
                `Held-out sample #${s.id}`;

            btn.classList.add('selected');
        });

        root.append(btn);
    });

    if (revision === visionRevision) root.firstElementChild?.click();
}

$('predict').addEventListener('click', async () => {
    if(!hasInk) {
        err(Error('Choose a sample or draw a digit first.'));
        return;
    }
    invalidateVision();
    const revision = visionRevision;
    $('predict').disabled = true;
    $('result-status').textContent = 'Analyzing on CPU…';

    const input = selectedSample!==null
        ? {sample_id:selectedSample}
        : {image:uploadData||draw.toDataURL('image/png')};

    try {
        const r = await api('/api/predict',{
            ...input,
            model:$('model').value,
            explain:true
        });
        if (revision === visionRevision) showPrediction(r);
    } catch (e) {
        if (revision === visionRevision) {
            $('result-status').textContent = 'Prediction failed.';
            err(e);
        }
    } finally {
        $('predict').disabled = false;
    }
});

function showPrediction(r) {
    $('pred-label').textContent = r.prediction;

    $('pred-conf').textContent =
        `${pct(r.confidence)} model score`;

    $('pred-label-info').textContent =
        r.label===null
            ? 'External input: true label unknown'
            : `True label ${r.label} · ${r.label===r.prediction?'correct':'incorrect'}`;

    $('result-status').textContent =
        `${r.model_latency_ms.toFixed(2)} ms`;

    const route = el('div',undefined,'route');

    r.route.forEach((x,i)=>{
        if(i) route.append(el('b','→'));
        route.append(el('span',names[x]||x));
    });

    $('route').replaceChildren(route);

    bars(
        'probs',
        r.probabilities.map((v,i)=>[String(i),v]),
        1,
        pct
    );

    drawGrid($('pixels'),r.pixels);

    if(r.occlusion) {
        drawGrid($('heat'),r.occlusion,true);
    }

    $('heatnote').textContent =
        `Occlusion from ${r.explanation_model}. Warm cells lower the selected-class score when removed; cool cells raise it.`;

    table(
        'compare',
        ['Model','Predicted digit','Score','Route'],
        r.comparisons.map(x=>[
            names[x.model],
            x.prediction,
            pct(x.confidence),
            x.route.join(' → ')
        ])
    );

    telemetry().catch(() => {});
}

function numbers() {
    const a = Number($('a').value);
    const b = Number($('b').value);

    if (
        !Number.isInteger(a) ||
        !Number.isInteger(b) ||
        a<0 || b<0 ||
        a>19 || b>19 ||
        $('a').value==='' ||
        $('b').value===''
    ) {
        throw Error('Enter whole numbers 0–19.');
    }

    return {a,b};
}

// Updated chart state management

let chartSource = 'generated';
let chartPair = null;
let revision = 0;
let reasonBusy = false;

const chartControls = [
    'make-chart',
    'read-chart',
    'text-reason',
    'chart-upload'
];

function reasonStatus(message) {
    $('reason-status').textContent = message;
}

function clearReason(message) {
    $('reason-output').replaceChildren(
        el('p',message,'muted')
    );
}

function clearChart() {
    chartData = null;
    chartPair = null;

    $('chart').removeAttribute('src');
    $('chart').hidden = true;

    $('save-chart').removeAttribute('href');
    $('save-chart').hidden = true;
}

function displayChart(image,source,pair=null) {
    chartData = image;
    chartSource = source;
    chartPair = pair;

    $('chart').src = image;
    $('chart').hidden = false;

    $('save-chart').href = image;
    $('save-chart').hidden = false;
}

function invalidateValues() {
    revision++;
    chartSource = 'generated';

    clearChart();

    clearReason(
        'Values changed. Generate or analyze the new chart.'
    );

    reasonStatus(
        'New values entered. Click Analyze chart or Generate & analyze.'
    );
}

for(const id of ['a','b']) {
    $(id).addEventListener('input',invalidateValues);
}

$('task').addEventListener('change',()=>{
    revision++;
    clearReason('Task changed. Run analysis again.');
    reasonStatus('Task changed. Ready for analysis.');
});

async function makeChart(pair,rev) {
    const r = await api(
        `/api/chart/example?a=${pair.a}&b=${pair.b}`
    );

    if(rev!==revision) return false;

    displayChart(r.image,'generated',pair);

    return true;
}

async function reasonAction(fn) {
    if(reasonBusy) return;

    clearErr();
    reasonBusy = true;

    for(const id of chartControls) {
        $(id).disabled = true;
    }

    const rev = ++revision;

    clearReason('Analyzing…');
    reasonStatus('Working…');

    try {
        await fn(rev);

    } catch(e) {
        if(rev===revision) {
            clearReason(
                'Analysis failed. See the message below the buttons.'
            );
            reasonStatus(e.message||String(e));
            err(e);
        }

    } finally {
        reasonBusy = false;

        for(const id of chartControls) {
            $(id).disabled = false;
        }
    }
}

async function analyzeChart(rev,forceGenerate=false) {
    const task = $('task').value;

    let pair = null;

    if(forceGenerate || chartSource!=='uploaded' || !chartData) {

        pair = numbers();

        if(
            forceGenerate ||
            !chartData ||
            !chartPair ||
            chartPair.a!==pair.a ||
            chartPair.b!==pair.b
        ) {
            if(!await makeChart(pair,rev)) return;
        }
    }

    const image = chartData;

    if(!image || rev!==revision) return;

    const r = await api('/api/chart/reason',{
        image,
        task
    });

    if(rev!==revision) return;

    if(
        pair &&
        (
            r.inputs[0]!==pair.a ||
            r.inputs[1]!==pair.b
        )
    ) {
        throw Error('Chart input mismatch. Please retry.');
    }

    showReason(r);

    reasonStatus(
        `Analyzed ${r.inputs.join(' and ')} (${
            chartSource==='uploaded'
                ? 'uploaded chart'
                : 'current generated chart'
        }).`
    );
}

$('make-chart').addEventListener('click',()=>{
    reasonAction(rev=>analyzeChart(rev,true));
});

$('read-chart').addEventListener('click',()=>{
    reasonAction(rev=>analyzeChart(rev));
});

$('text-reason').addEventListener('click',()=>{
    reasonAction(async rev=>{
        const pair = numbers();
        const task = $('task').value;

        if(!await makeChart(pair,rev)) return;

        const r = await api('/api/reason',{
            ...pair,
            task
        });

        if(rev!==revision) return;

        if(
            r.inputs[0]!==pair.a ||
            r.inputs[1]!==pair.b
        ) {
            throw Error('Text input mismatch. Please retry.');
        }

        showReason(r);

        reasonStatus(
            `Analyzed ${r.inputs.join(' and ')} (text-only comparison).`
        );
    });
});

$('chart-upload').addEventListener('change',async e=>{
    const file = e.target.files[0];

    if(!file) return;

    await reasonAction(async rev=>{
        clearChart();

        if(file.type!=='image/png') {
            throw Error('Choose an OmniMind template PNG.');
        }

        const data = await readFile(file);

        if(rev!==revision) return;

        displayChart(data,'uploaded');

        await analyzeChart(rev);
    });

    e.target.value = '';
});

function showReason(r) {
    const root = $('reason-output');

    root.replaceChildren(
        el(
            'p',
            `Input values: ${r.inputs.join(' and ')} · ${r.task}`,
            'muted'
        )
    );

    for(const [label,data] of [
        ['Base Transformer',r.base],
        ['LoRA-adapted Transformer',r.adapted]
    ]) {
        const card = el('div',undefined,'response-card');

        card.append(
            el('strong',label),
            el('div',data.generated||'(empty output)','generated'),
            el(
                'p',
                data.exact_match
                    ? 'Exact match'
                    : 'Does not match verified target',
                data.exact_match?'good':'bad'
            ),
            el('small',`Target: ${data.expected}`,'muted')
        );

        root.append(card);
    }

    const card = el('div',undefined,'response-card');

    card.append(
        el('strong','Independently verified facts'),
        el(
            'p',
            `Sum ${r.verified.sum} · Largest ${r.verified.largest} · ${r.verified.parity}`,
            'good'
        ),
        el(
            'small',
            'Computed with deterministic arithmetic, not generated by the model.',
            'muted'
        )
    );

    root.append(card);
}

// Application initialization

(async()=>{
    try {
        const h = await api('/api/health');

        $('health').textContent =
            h.status==='ok'
                ? '● Real CPU models'
                : 'Unavailable';

        let workspaces;
        [evidence,registry,workspaces] = await Promise.all([
            api('/api/benchmark'),
            api('/api/registry'),
            api('/api/workspaces')
        ]);
        document.querySelectorAll('[data-workspace]').forEach(link => {
            link.hidden = !workspaces.includes(link.getAttribute('href'));
        });

        populate();

        await Promise.all([
            loadSamples(),
            telemetry()
        ]);

        if(revision===0) {
            const pair = numbers();

            await makeChart(pair,revision);

            if(revision===0) {
                reasonStatus(
                    'Ready. Analyze the chart or change the values.'
                );
            }
        }

    } catch(e) {
        $('health').textContent = 'Offline';
        err(e);
    }
})();
