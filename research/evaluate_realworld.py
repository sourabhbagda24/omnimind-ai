"""Evaluate your independently labelled examples; no prefilled predictions.
Manifest is a list of objects: task, file (relative to manifest), question,
text, expected (answer string/list), expected_boxes (list of label + xyxy).
"""
import argparse,base64,json,time
from pathlib import Path
import urllib.request,urllib.error
from omnimind.realworld_core import ART,qa_metrics,char_error

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); i=x*y
    return i/max(1e-12,max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-i)

def detection_metrics(pred,gt):
    matched=set(); tp=0
    for p in sorted(pred,key=lambda x:-x['score']):
        cand=[(iou(p['box'],g['box']),i) for i,g in enumerate(gt) if i not in matched and p['label'].lower()==g['label'].lower()]
        if cand and max(cand)[0]>=.5: tp+=1; matched.add(max(cand)[1])
    return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp,'precision':tp/max(1,len(pred)),'recall':tp/max(1,len(gt))}

def main():
    p=argparse.ArgumentParser(); p.add_argument('manifest',type=Path); p.add_argument('--port',type=int,default=8000); a=p.parse_args(); raw=json.loads(a.manifest.read_text(encoding='utf-8')); records=[]
    if not isinstance(raw,list) or not raw: raise ValueError('Manifest must contain labelled examples')
    for i,row in enumerate(raw):
        body={k:row[k] for k in ('task','text','question','backend','hybrid','threshold','force_ocr') if k in row}; task=body['task']; path=row.get('file')
        if path:
            f=(a.manifest.parent/path).resolve(); body['filename']=f.name; body['file']=base64.b64encode(f.read_bytes()).decode('ascii')
        t=time.perf_counter(); rec={'index':i,'task':task}
        try:
            req=urllib.request.Request(f'http://127.0.0.1:{a.port}/real-world/api/run',json.dumps(body).encode(),headers={'Content-Type':'application/json'},method='POST')
            with urllib.request.urlopen(req,timeout=930) as f: r=json.load(f)['result']
            expected=row.get('expected'); rec['result']={k:v for k,v in r.items() if k not in ('image','pages','sources')}
            if task=='ocr' and isinstance(expected,str): rec['cer']=char_error('\n'.join(p['text'] for p in r['pages']),expected)
            elif task=='detect' and 'expected_boxes' in row: rec.update(detection_metrics(r['detections'],row['expected_boxes']))
            elif expected is not None and 'answer' in r: rec.update(qa_metrics(r['answer'],expected if isinstance(expected,list) else [expected]))
            elif expected is not None and 'predictions' in r: rec['exact']=float(next(iter(r['predictions'].values()))['label']==expected)
            else: rec['unscored']='Provide a reference; summary quality needs human review.'
            rec['ok']=True
        except Exception as e: rec.update(ok=False,error=str(e))
        rec['seconds']=time.perf_counter()-t; records.append(rec); print(i+1,task,'ok' if rec['ok'] else 'failed',flush=True)
    out=ART/'live'; out.mkdir(parents=True,exist_ok=True)
    result={'n':len(records),'successful':sum(r['ok'] for r in records),'failed':sum(not r['ok'] for r in records),'scored':sum(any(k in r for k in ('cer','exact','tp')) for r in records),'records':records,'scope':'Independent user-labelled examples only; detection boxes refer to the processed image dimensions.'}
    (out/'report.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8'); print('Saved:',out/'report.json')
if __name__=='__main__':main()
