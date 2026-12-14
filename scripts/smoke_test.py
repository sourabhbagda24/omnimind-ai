"""Verify a running authorized OmniMind deployment using only standard library."""
import argparse, base64, json, urllib.request, urllib.error
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('base_url',nargs='?',default='http://127.0.0.1:8000');p.add_argument('--output',type=Path)
    p.add_argument('--profile',choices=('basic','full'));a=p.parse_args();base=a.base_url.rstrip('/');checks=[]
    def req(path,body=None,status=200,with_headers=False):
        payload = body if isinstance(body,bytes) else json.dumps(body).encode() if body is not None else None
        r=urllib.request.Request(base+path,data=payload,headers={'Content-Type':'application/json'} if payload is not None else {})
        try: resp=urllib.request.urlopen(r,timeout=30)
        except urllib.error.HTTPError as e: resp=e
        with resp:
            assert resp.status==status,(path,resp.status,resp.read()[:200])
            raw=resp.read()
            result=json.loads(raw) if 'application/json' in resp.headers.get('Content-Type','') else raw
            return (result,resp.headers) if with_headers else result
    def check(label,ok):
        assert ok,label;checks.append(label);print('PASS',label)
    check('Landing page',b'OmniMind' in req('/'))
    check('CPU health',req('/api/health')['mode']=='real_cpu_models')
    check('Test examples',len(req('/api/examples?limit=10')['examples'])==10)
    check('All comparison models',len(req('/api/predict',{'sample_id':0})['comparisons'])==6)
    check('Invalid input rejected',bool(req('/api/predict',{'pixels':[0]*63},422)))
    check('Verified reasoning',req('/api/reason',{'a':3,'b':8})['verified']['sum']==11)
    chart=req('/api/chart/example?a=6&b=8');check('Image reasoning',req('/api/chart/reason',{'image':chart['image']})['verified']['sum']==14)
    check('Actual benchmark evidence',req('/api/benchmark')['vision']['split']['test']==360)
    check('Registry',len(req('/api/registry')['manifest']['sha256'])==6)
    check('Training not public',bool(req('/api/train',{},404)))
    if a.profile:
        _, headers = req('/',with_headers=True)
        check('Browser security headers',headers.get('X-Content-Type-Options') == 'nosniff' and
              headers.get('X-Frame-Options') == 'DENY' and headers.get('Referrer-Policy') == 'no-referrer' and
              "frame-ancestors 'none'" in headers.get('Content-Security-Policy',''))
        check('Oversized inference input rejected',bool(req('/api/predict',b' '*1_100_001,413)))
        if a.profile == 'basic':
            check('Full model routes absent',bool(req('/real-world/api/status',status=404)) and
                  bool(req('/real-world/api/run',{'task':'textvqa'},404)))
        else:
            registry = req('/real-world/api/status')
            check('Full adapter registry',{'squad','chartqa','textvqa'} <= registry.keys())
            document = base64.b64encode(b'OmniMind production smoke test document').decode()
            body = {'task':'ocr','filename':'smoke.txt','file':document}
            raw, stream_headers = req('/real-world/api/stream',body,with_headers=True)
            events = [json.loads(line) for line in raw.splitlines()]
            check('Full document stream',stream_headers.get('Content-Type','').startswith('application/x-ndjson') and
                  events[0]['type']=='status' and events[-1]['type']=='result' and
                  'production smoke test document' in events[-1]['data']['result']['text'])
    result={'url':base,'profile':a.profile,'passed':len(checks),'checks':checks}
    if a.output:a.output.write_text(json.dumps(result,indent=2))
    print(f'{len(checks)} HTTP checks passed')
if __name__=='__main__':main()
