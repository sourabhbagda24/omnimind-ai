"""Standalone CPU research inference. Original OCR and UCI models are unchanged."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .language import TOKEN, TOKENS, forward
from .models import linear, quant_linear, softmax

CONTEXT = 24
TASKS = ('sum', 'max', 'parity', 'report')


def digits(n, width):
    return [TOKEN[c] for c in str(n).zfill(width)[::-1]]


def prompt(task, a, b):
    if task not in TASKS or not (0 <= a <= 99 and 0 <= b <= 99):
        raise ValueError('Use operands 0 to 99 and a supported task.')
    if task == 'report':
        # Report generation uses verified facts, not neural arithmetic.
        body = digits(a+b, 3) + digits(max(a,b), 2) + [TOKEN['odd' if (a+b)%2 else 'even']]
    else:
        body = digits(a, 2) + digits(b, 2)
    return [TOKEN['<bos>'], TOKEN[task], *body, TOKEN['<sep>']]


def target(task, a, b):
    p = TOKEN['odd' if (a+b)%2 else 'even']
    values = {'sum': digits(a+b, 3), 'max': digits(max(a,b), 2), 'parity': [p],
              'report': [TOKEN['total'], *digits(a+b,3), TOKEN['largest'], *digits(max(a,b),2), TOKEN['parity'], p]}
    return values[task] + [TOKEN['<eos>']]


def display(task, ids):
    def number(tokens):
        return str(int(''.join(TOKENS[int(i)] for i in tokens[::-1])))
    if not ids or ids[-1] != TOKEN['<eos>']:
        return 'Incomplete: ' + ' '.join(TOKENS[int(i)] for i in ids)
    a = ids[:-1]
    try:
        if task in ('sum','max') and len(a)==(3 if task=='sum' else 2) and all(TOKENS[i] in '0123456789' and len(TOKENS[i])==1 for i in a):
            return number(a)
        if task=='parity' and len(a)==1 and a[0] in (TOKEN['odd'], TOKEN['even']):
            return TOKENS[a[0]]
        if task=='report' and len(a)==9 and a[0]==TOKEN['total'] and a[4]==TOKEN['largest'] and a[7]==TOKEN['parity'] and a[8] in (TOKEN['odd'],TOKEN['even']) and all(len(TOKENS[i])==1 and TOKENS[i].isdigit() for i in a[1:4]+a[5:7]):
            return f'total {number(a[1:4])}, largest {number(a[5:7])}, parity {TOKENS[a[8]]}'
    except (ValueError, IndexError):
        pass
    return 'Invalid format: ' + ' '.join(TOKENS[int(i)] for i in a)


def generate(task, a, b, weights):
    p = prompt(task,a,b)
    out = []
    for _ in range(11):
        t = int(forward(p+out, weights)[-1].argmax())
        out.append(t)
        if t == TOKEN['<eos>']:
            break
    return out


def load_bundle(path):
    p = Path(path)
    m = json.loads((p/'manifest.json').read_text(encoding='utf-8'))
    if set(m['sha256']) != {'weights.npz','report.json'}:
        raise ValueError('Invalid research bundle manifest')
    for name, expected in m['sha256'].items():
        if hashlib.sha256((p/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Research bundle checksum mismatch: '+name)
    with np.load(p/'weights.npz',allow_pickle=False) as f:
        a = {k:f[k] for k in f.files}
    return a,json.loads((p/'report.json').read_text(encoding='utf-8'))


def features(x):
    return np.asarray(x,np.float32).reshape(-1,14,2,14,2).mean((2,4)).reshape(-1,196)


def student_logits(x,a,quantized=False):
    x=features(x)
    if quantized:
        x=np.maximum(quant_linear(x,a['q1'],a['scale1'],a['b1']),0)
        return quant_linear(x,a['q2'],a['scale2'],a['b2'])
    return linear(np.maximum(linear(x,a['w1'],a['b1']),0),a['w2'],a['b2'])


def student_probs(x,a,quantized=False):
    return softmax(student_logits(x,a,quantized)/float(a['temp_int8' if quantized else 'temp_fp32']))


def state(p,x,stage):
    p=np.asarray(p,np.float32).reshape(10)
    s=np.sort(p)
    return np.r_[p,s[-1]-s[-2],np.mean(x),np.std(x),float(stage)].astype(np.float32)


def qvalues(s,a):
    return linear(np.maximum(linear(s,a['r1w'],a['r1b']),0),a['r2w'],a['r2b'])


def route(x,a,svm,cnn,policy='dqn',threshold=.9):
    """Call expensive models lazily. Costs are normalized simulated units."""
    p=student_probs(x,a,True)[0]; path=['int8']; cost=.03
    action=int(qvalues(state(p,x,0),a).argmax()) if policy=='dqn' else (2 if p.max()<threshold else 0)
    if action==1:
        p=svm(); path.append('svm'); cost+=.05
        q=qvalues(state(p,x,1),a)
        action=0 if q[0]>=q[2] else 2
    if action==2:
        p=cnn(); path.append('cnn'); cost+=.14
    return p,path,cost
