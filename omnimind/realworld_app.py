"""New app wrapper: legacy cloud/vision/research routes remain unchanged."""
import asyncio, gc, hashlib, json, logging, os, subprocess, sys, tempfile, threading, time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel,ConfigDict,Field
from .cloud_app import app as legacy
from . import ocr_app
from .app import workspaces
from .realworld_core import ROOT,ART
from .adapter_store import MODELS, run_root, validate_run

STATIC=ROOT/'omnimind'/'static'
log=logging.getLogger(__name__)
app=FastAPI(title='OmniMind Real-world AI Suite',version='5.0',docs_url='/real-world/docs',openapi_url='/real-world/openapi.json',redoc_url=None)
REPEAT_CACHE_TTL = 300
REPEAT_CACHE_LIMIT = 16
WORKER_TIMEOUT = 900
repeat_cache = OrderedDict()
repeat_cache_lock = threading.Lock()

class RealworldBodyLimit:
    def __init__(self,app): self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']!='http' or not scope.get('path','').startswith('/real-world/') or scope['method']!='POST': return await self.app(scope,receive,send)
        limit=12*1024*1024; body=bytearray()
        while True:
            e=await receive()
            if e['type']=='http.disconnect': return
            body.extend(e.get('body',b''))
            if len(body)>limit: return await JSONResponse({'detail':'Request exceeds 12 MiB'},413)(scope,receive,send)
            if not e.get('more_body'): break
        sent=False
        async def replay():
            nonlocal sent
            if not sent: sent=True; return {'type':'http.request','body':bytes(body),'more_body':False}
            return await receive()
        return await self.app(scope,replay,send)
app.add_middleware(RealworldBodyLimit)

@app.middleware('http')
async def headers(req:Request,call_next):
    r=await call_next(req)
    if req.url.path.startswith('/real-world'):
        r.headers['Cache-Control']='no-store'; r.headers['X-Content-Type-Options']='nosniff'; r.headers['X-Frame-Options']='DENY'; r.headers['Referrer-Policy']='no-referrer'
        if req.url.path!='/real-world/docs': r.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    return r

class Job(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    task:Literal['wine','news','detect','ocr','rag','summary','qa','caption','vqa','chartqa','textvqa','photo']
    text:str=Field(default='',max_length=100000)
    question:str=Field(default='',max_length=1000)
    file:str|None=Field(default=None,max_length=11184812)
    filename:str=Field(default='input',max_length=240)
    threshold:float=Field(default=.35,ge=.05,le=.99)
    backend:Literal['extractive','qwen','squad','auto']='extractive'
    hybrid:bool=True
    force_ocr:bool=False
    reference:str=Field(default='',max_length=20000)


def repeat_key(job, request):
    if (os.environ.get('OMNI_REPEAT_CACHE') != '1' or request.client is None
            or request.client.host not in ('127.0.0.1', '::1')):
        return None
    task = 'squad' if job.task == 'qa' and job.backend == 'squad' else job.task
    if task not in MODELS:
        return None
    folder = run_root()/task
    try:
        files = [folder/'evaluation.json', *sorted((folder/'adapter').iterdir())]
        manifest = folder/'import_manifest.json'
        if manifest.is_file():
            files.append(manifest)
        fingerprint = [(file.name, (stat := file.stat()).st_size, stat.st_mtime_ns) for file in files]
    except OSError:
        return None
    profile = (str(folder.resolve()), MODELS[task], fingerprint, os.environ.get('OMNI_CHARTQA_EDGE'))
    state = hashlib.sha256(json.dumps(profile).encode('utf-8'))
    state.update(job.model_dump_json().encode('utf-8'))
    return state.digest()


def cached_response(key):
    if key is None:
        return None
    with repeat_cache_lock:
        entry = repeat_cache.pop(key, None)
        if entry is None or time.monotonic()-entry[0] >= REPEAT_CACHE_TTL:
            return None
        repeat_cache[key] = entry
    return {**entry[1], 'worker_elapsed_ms':0, 'cache_hit':True}


def remember_response(key, result):
    if key is not None and result.get('ok') and result.get('result', {}).get('answer'):
        with repeat_cache_lock:
            repeat_cache[key] = (time.monotonic(), result)
            repeat_cache.move_to_end(key)
            while len(repeat_cache) > REPEAT_CACHE_LIMIT:
                repeat_cache.popitem(last=False)

@app.get('/real-world',include_in_schema=False)
def page(): return FileResponse(STATIC/'realworld.html')

@app.get('/api/workspaces',include_in_schema=False)
def full_workspaces():
    return [*workspaces(), '/real-world']

@app.get('/real-world/ui.js',include_in_schema=False)
def js(): return FileResponse(STATIC/'realworld.js',media_type='application/javascript')
@app.get('/real-world/ui.css',include_in_schema=False)
def css(): return FileResponse(STATIC/'realworld.css',media_type='text/css')

@app.get('/real-world/api/status')
def status():
    out={}
    for task in ('wine','news','photo','router','quantization','retrieval','live'):
        f=ART/task/'report.json'
        if f.is_file():
            try:
                r=json.loads(f.read_text(encoding='utf-8')); out[task]={'status':'report_present','report':{k:v for k,v in r.items() if k not in ('vocabulary','rows','examples','records')}}
            except (ValueError,OSError): out[task]={'status':'invalid_report'}
        else: out[task]={'status':'not_run'}
    for task, model in MODELS.items():
        p=run_root()/task
        if p.is_dir():
            try:
                _, r=validate_run(p, task, *model)
                out[task]={'status':'files_present_not_live_verified','report':{k:v for k,v in r.items() if k not in ('examples','rows','history')}}
            except (ValueError,OSError) as exc: out[task]={'status':'invalid_report','detail':str(exc)}
        else: out[task]={'status':'not_trained'}
    return out


def worker_env():
    return {**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
            'PYTHONUTF8':'1','TOKENIZERS_PARALLELISM':'false','HF_HUB_DISABLE_TELEMETRY':'1'}


def worker_command(request, result):
    return [sys.executable, '-m', 'omnimind.realworld_worker', str(request), str(result)]


def worker_result(result_file, returncode, error_tail):
    if returncode != 0 or not result_file.is_file():
        log.error('Real-world worker failed: %s\n%s', returncode, error_tail)
        raise HTTPException(503, 'Model process failed. Check the server log for memory or dependency errors.')
    try:
        result = json.loads(result_file.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise HTTPException(503, 'The model worker returned an invalid response.') from exc
    if not result.get('ok'):
        log.warning('Real-world worker: %s', error_tail)
        raise HTTPException(422 if result.get('error_type') == 'ValueError' else 503,
                            result.get('error','Worker failed'))
    return result


def small_job(task):
    from .realworld_worker import photo_onnx_available
    return task in ('wine','news') or (task == 'photo' and photo_onnx_available())


def run_small_job(b):
    from .realworld_worker import run

    start = time.perf_counter()
    try:
        result = run(b.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, 'Classifier artifacts could not be read.') from exc
    return {'ok':True, 'result':result, 'worker_elapsed_ms':round((time.perf_counter()-start)*1000, 2)}


def read_error_tail(path):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-5000))
        return stream.read().decode('utf-8', errors='replace')


@contextmanager
def worker_directory():
    directory = tempfile.TemporaryDirectory(prefix='omni_realworld_')
    try:
        yield Path(directory.name)
    finally:
        for delay in (0, .05, .15, .35, .75):
            if delay:
                time.sleep(delay)
            try:
                directory.cleanup()
                break
            except PermissionError:
                # A Windows child or file scanner can briefly retain a handle after exit.
                if os.name != 'nt':
                    raise
        else:
            log.warning('Timed out waiting to remove the worker directory.')


@app.post('/real-world/api/run')
def run(b:Job, request:Request):
    if small_job(b.task):
        return run_small_job(b)
    key = repeat_key(b, request)
    if (previous := cached_response(key)) is not None:
        return previous
    if not ocr_app.SLOT.acquire(blocking=False): raise HTTPException(429,'Another heavy model is running. Retry after it completes.')
    try:
        ocr_app.HEAVY=None; ocr_app.HEAVY_NAME=None; gc.collect()
        with worker_directory() as root:
            req, res, errors = (root/name for name in ('request.json','result.json','errors.log'))
            req.write_text(b.model_dump_json(),encoding='utf-8')
            with errors.open('wb') as stderr:
                proc = subprocess.Popen(worker_command(req,res),cwd=ROOT,env=worker_env(),
                                        stdout=subprocess.DEVNULL,stderr=stderr)
                try:
                    proc.wait(timeout=WORKER_TIMEOUT)
                finally:
                    stop_worker(proc)
            result = worker_result(res, proc.returncode, read_error_tail(errors))
            remember_response(key, result)
            return result
    except subprocess.TimeoutExpired as e: raise HTTPException(504,'Worker exceeded 15-minute timeout; try smaller input or a lighter backend.') from e
    finally: ocr_app.SLOT.release()


def frame(kind, data):
    return json.dumps({'type':kind, 'data':data}, ensure_ascii=False)+'\n'


def stop_worker(proc):
    if proc.poll() is not None:
        return
    if os.name == 'nt':
        # The Windows virtualenv launcher can leave its child holding the worker logs.
        try:
            result = subprocess.run(['taskkill.exe','/PID',str(proc.pid),'/T','/F'],
                                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
            if result.returncode and proc.poll() is None:
                log.warning('Windows worker tree shutdown returned %s for PID %s', result.returncode, proc.pid)
        except (OSError, subprocess.TimeoutExpired):
            log.warning('Unable to stop the Windows worker tree for PID %s', proc.pid)
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=5)


@app.post('/real-world/api/stream')
async def stream(b: Job, request:Request):
    """NDJSON progress, generated text fragments, and one terminal result or error."""
    async def events():
        if small_job(b.task):
            try:
                yield frame('result', await asyncio.to_thread(run_small_job, b))
            except HTTPException as exc:
                yield frame('error', {'status':exc.status_code, 'detail':exc.detail})
            return
        key = await asyncio.to_thread(repeat_key, b, request)
        if (previous := cached_response(key)) is not None:
            yield frame('status', 'Reusing a recent result for the same input.')
            yield frame('result', previous)
            return
        if not ocr_app.SLOT.acquire(blocking=False):
            yield frame('error', {'status':429, 'detail':'Another heavy model is running.'})
            return
        try:
            ocr_app.HEAVY=None; ocr_app.HEAVY_NAME=None
            await asyncio.to_thread(gc.collect)
            yield frame('status', 'Loading model and processing input…')
            with worker_directory() as root:
                req,res,output,errors = (root/name for name in ('request.json','result.json','events.log','errors.log'))
                req.write_text(b.model_dump_json(), encoding='utf-8')
                with output.open('wb') as stdout, errors.open('wb') as stderr, output.open('rb') as reader:
                    proc = subprocess.Popen([*worker_command(req,res), '--stream'], cwd=ROOT,
                                            env=worker_env(), stdout=stdout, stderr=stderr)
                    started = last_event = time.monotonic()
                    pending = b''
                    try:
                        while True:
                            completed = proc.poll() is not None
                            pending += reader.read()
                            *lines, pending = pending.split(b'\n')
                            for line in lines:
                                if line.startswith(b'OMNI_EVENT '):
                                    event = json.loads(line[len(b'OMNI_EVENT '):])
                                    yield frame(event['type'], event['data'])
                                    last_event = time.monotonic()
                            if completed:
                                break
                            if time.monotonic()-started >= WORKER_TIMEOUT:
                                raise HTTPException(504, 'Model worker timed out.')
                            if time.monotonic()-last_event >= 10:
                                yield frame('heartbeat', None)
                                last_event = time.monotonic()
                            await asyncio.sleep(.1)
                    finally:
                        stop_worker(proc)
                result = worker_result(res, proc.returncode, read_error_tail(errors))
                remember_response(key, result)
                yield frame('result', result)
        except HTTPException as exc:
            yield frame('error', {'status':exc.status_code,'detail':exc.detail})
        except (OSError, ValueError, subprocess.SubprocessError):
            log.exception('Streaming model worker failed')
            yield frame('error', {'status':503,'detail':'Model worker failed. See the server log.'})
        finally:
            ocr_app.SLOT.release()

    return StreamingResponse(events(), media_type='application/x-ndjson', headers={'X-Accel-Buffering':'no'})

# Route order matters: mount legacy only after the new API/static endpoints.
app.mount('/',legacy)
