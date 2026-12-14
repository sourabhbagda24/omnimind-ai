"""Evaluate a labelled, independent handwriting image set against local OCR API.
Manifest CSV header: file,mode,label. Keep this set out of all training.
"""
import argparse,base64,csv,json,mimetypes,time,urllib.request,urllib.error
from pathlib import Path


def distance(a,b):
    row=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        new=[i]
        for j,d in enumerate(b,1): new.append(min(new[-1]+1,row[j]+1,row[j-1]+(c!=d)))
        row=new
    return row[-1]


def request(base,path,body=None):
    data=json.dumps(body).encode() if body is not None else None
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r: return json.load(r)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--url',default='http://127.0.0.1:8000');p.add_argument('--manifest',type=Path);p.add_argument('--output',type=Path,default=Path('ocr_live_report.json')); args=p.parse_args()
    base=args.url.rstrip('/')
    status=request(base,'/api/ocr/status'); print('Status:',status)
    for expr,want in [('12+34=','46'),('6×7','42'),('2+3*4','14'),('8/3','8/3')]:
        assert request(base,'/api/ocr/calculate',{'expression':expr})['exact']==want
    try: request(base,'/api/ocr/calculate',{'expression':'9/0'})
    except urllib.error.HTTPError as e: assert e.code==422
    else: raise AssertionError('Division by zero was not rejected')
    print('Arithmetic API: passed.')
    if args.manifest is None:
        print('Pass --manifest path/to/labels.csv for labelled image evaluation. No accuracy inferred from smoke checks.'); return
    with args.manifest.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    if not rows or len(rows)>1000: raise SystemExit('Use 1–1000 labelled images.')
    results=[]
    for row in rows:
        path=args.manifest.parent/row['file']; mode=row['mode']; label=row['label']
        if mode not in ('single','multi','sequence','equation','text') or not label: raise ValueError('Invalid mode or empty label')
        typ=mimetypes.guess_type(path.name)[0]; raw=path.read_bytes()
        if typ not in ('image/png','image/jpeg','image/webp') or len(raw)>700000: raise ValueError('Unsupported image: '+str(path))
        image='data:'+typ+';base64,'+base64.b64encode(raw).decode()
        start=time.perf_counter()
        try:
            r=request(base,'/api/ocr/recognize',{'mode':mode,'image':image}); pred=str(r.get('candidate') or '')
            accepted=bool(r.get('accepted')); err=None
        except (urllib.error.URLError,TimeoutError) as e:
            pred='';accepted=False;err=str(e)
        results.append({'file':row['file'],'mode':mode,'label':label,'candidate':pred,'accepted':accepted,'error':err,'wall_ms':(time.perf_counter()-start)*1000})
        print(mode,path.name,'=>',pred,'expected:',label, 'accepted:',accepted, 'error:',err)
    metrics={}
    for mode in sorted(set(r['mode'] for r in results)):
        group=[r for r in results if r['mode']==mode]; ok=[r for r in group if r['error'] is None]; accepted=[r for r in ok if r['accepted']]
        metrics[mode]={'n':len(group),'errors':len(group)-len(ok),'exact_match_all':sum(r['candidate']==r['label'] for r in group)/len(group),
                       'cer':sum(distance(r['label'],r['candidate']) for r in group)/sum(len(r['label']) for r in group),
                       'coverage':len(accepted)/len(group),'accepted_accuracy':sum(r['candidate']==r['label'] for r in accepted)/len(accepted) if accepted else None}
    args.output.write_text(json.dumps({'scope':'User-supplied labelled independent images; includes API failures as nonmatches. Scores not proof of general accuracy.', 'metrics':metrics,'results':results},indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(metrics,indent=2));print('Saved:',args.output)

if __name__=='__main__': main()
