"""Bounded local document/image processing and retrieval primitives."""
from __future__ import annotations
import base64, binascii, io, math, re, unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts_realworld'
MAX_BYTES=8*1024*1024
MAX_PIXELS=16_000_000
MAX_PAGES=12
MAX_TEXT=100_000

def decode_upload(data):
    if not isinstance(data,str) or len(data)>((MAX_BYTES+2)//3)*4: raise ValueError('File exceeds 8 MiB')
    try: raw=base64.b64decode(data,validate=True)
    except (ValueError,binascii.Error) as e: raise ValueError('Invalid file encoding') from e
    if not raw or len(raw)>MAX_BYTES: raise ValueError('Empty or oversized file')
    return raw

def image_from_bytes(raw):
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('PNG','JPEG','WEBP','TIFF','BMP'): raise ValueError('Unsupported image format')
            if im.width*im.height>MAX_PIXELS: raise ValueError('Image exceeds 16 megapixels')
            im=ImageOps.exif_transpose(im)
            if 'A' in im.getbands() or 'transparency' in im.info:
                a=im.convert('RGBA'); bg=Image.new('RGBA',a.size,'white'); bg.alpha_composite(a); im=bg.convert('RGB')
            else: im=im.convert('RGB')
            im.thumbnail((2400,2400)); return im.copy()
    except (OSError,Image.DecompressionBombError) as e: raise ValueError('Invalid or oversized image') from e

def png_url(im):
    f=io.BytesIO(); im.save(f,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode('ascii')

def ocr_lines(im,engine):
    # RapidOCR ndarray input uses OpenCV BGR channel order.
    r=engine(np.asarray(im.convert('RGB'))[:,:,::-1].copy())
    txt=getattr(r,'txts',None); boxes=getattr(r,'boxes',None); scores=getattr(r,'scores',None)
    if txt is None or boxes is None or scores is None: return []
    rows=[]
    for t,b,s in zip(txt,boxes,scores):
        pts=np.asarray(b,dtype=float)
        if pts.shape!=(4,2) or not np.isfinite(pts).all() or not math.isfinite(float(s)): continue
        rows.append({'text':str(t),'box':pts.round(1).tolist(),'score':round(float(s),4)})
    # Approximate reading order: top-to-bottom, then left-to-right in nearby rows.
    heights=[max(1,max(p[1] for p in x['box'])-min(p[1] for p in x['box'])) for x in rows]
    step=max(4,float(np.median(heights))*.65) if heights else 4
    rows.sort(key=lambda x:(round(min(p[1] for p in x['box'])/step),min(p[0] for p in x['box'])))
    return rows

def extract_pages(raw,name,ocr_factory,force_ocr=False):
    """Text PDFs, scanned PDFs, images, TXT. Page-local errors are explicit."""
    if len(raw)>MAX_BYTES: raise ValueError('File exceeds 8 MiB')
    if raw.startswith(b'%PDF-') or name.lower().endswith('.pdf'):
        from pypdf import PdfReader
        try: reader=PdfReader(io.BytesIO(raw),strict=False)
        except Exception as e: raise ValueError('Invalid PDF') from e
        if reader.is_encrypted: raise ValueError('Encrypted PDF unsupported')
        count=len(reader.pages)
        if not 1<=count<=MAX_PAGES: raise ValueError('PDF must contain 1-12 pages')
        doc=None; engine=None; pages=[]
        try:
            for i,p in enumerate(reader.pages):
                try: text=p.extract_text() or ''
                except Exception: text=''
                if not force_ocr and len(text.strip())>=20:
                    pages.append({'page':i+1,'method':'embedded PDF text','text':text[:MAX_TEXT],'lines':[]}); continue
                if doc is None:
                    import pypdfium2 as pdfium
                    doc=pdfium.PdfDocument(raw)
                if engine is None: engine=ocr_factory()
                page=doc[i]; bitmap=None
                try:
                    w,h=page.get_size(); scale=min(2.5,2200/max(w,h,1))
                    bitmap=page.render(scale=scale); im=bitmap.to_pil().convert('RGB').copy()
                    lines=ocr_lines(im,engine)
                    pages.append({'page':i+1,'method':'printed OCR','text':'\n'.join(x['text'] for x in lines),'lines':lines,'size':list(im.size)})
                finally:
                    if bitmap is not None: bitmap.close()
                    page.close()
        finally:
            if doc is not None: doc.close()
        return pages
    if name.lower().endswith(('.txt','.md','.csv')):
        try: text=raw.decode('utf-8-sig')
        except UnicodeError as e: raise ValueError('Text file must use UTF-8') from e
        return [{'page':1,'method':'UTF-8 text','text':text[:MAX_TEXT],'lines':[]}]
    im=image_from_bytes(raw); lines=ocr_lines(im,ocr_factory())
    return [{'page':1,'method':'printed OCR','text':'\n'.join(x['text'] for x in lines),'lines':lines,'size':list(im.size)}]

def chunks(pages,words=140,overlap=30):
    if not 0<=overlap<words: raise ValueError('Invalid chunk settings')
    out=[]; budget=MAX_TEXT
    for p in pages:
        text=p['text'][:budget]; budget-=len(text)
        w=text.split()
        for i in range(0,len(w),words-overlap):
            out.append({'id':len(out)+1,'page':p['page'],'text':' '.join(w[i:i+words])})
            if i+words>=len(w): break
        if budget<=0: break
    return out[:400]

def terms(s): return re.findall(r"[\w]+",unicodedata.normalize('NFKC',s).lower())

def bm25(query,docs):
    q=set(terms(query))-set('the a an is are was were of in on to for and or what which when where who how why does do did it this that with from about be can could should would'.split()); bag=[Counter(terms(d['text'])) for d in docs]; lens=np.array([sum(x.values()) for x in bag],float)
    if not bag: return np.zeros(0)
    avg=max(1,lens.mean()); scores=np.zeros(len(bag))
    for t in q:
        df=sum(t in b for b in bag); idf=math.log(1+(len(bag)-df+.5)/(df+.5))
        f=np.array([b.get(t,0) for b in bag],float); scores+=idf*f*2.5/(f+1.5*(.25+.75*lens/avg))
    return scores

def retrieve(query,docs,embeddings=None,k=3):
    if not docs or not query.strip(): return []
    lex=bm25(query,docs); sem=None
    if embeddings is not None:
        arr=np.asarray(embeddings,float)
        if arr.ndim!=2 or arr.shape[0]!=len(docs)+1 or not np.isfinite(arr).all(): raise ValueError('Invalid embeddings')
        norms=np.linalg.norm(arr,axis=1,keepdims=True); arr=arr/np.maximum(norms,1e-12); sem=arr[1:]@arr[0]
    fused=np.zeros(len(docs))
    for s in [lex]+([sem] if sem is not None else []):
        for rank,i in enumerate(np.argsort(-s,kind='stable')):
            if (s[i]>0 if s is lex else s[i]>=.28): fused[i]+=1/(60+rank+1)
    ids=[i for i in np.argsort(-fused,kind='stable') if fused[i]>0][:k]
    return [{**docs[i],'bm25':round(float(lex[i]),5),'semantic_cosine':None if sem is None else round(float(sem[i]),5),'rank_score':round(float(fused[i]),6)} for i in ids]

def normalize(s):
    import string
    s=''.join(c for c in str(s).lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())

def qa_metrics(pred,refs):
    p=normalize(pred); best_f=0.; best_e=0.
    for ref in refs:
        t=normalize(ref); best_e=max(best_e,float(p==t)); a=p.split(); b=t.split(); n=sum((Counter(a)&Counter(b)).values())
        f=2*n/(len(a)+len(b)) if a or b else 1.
        best_f=max(best_f,f)
    return {'exact':best_e,'f1':best_f}

def char_error(pred,ref):
    a=str(pred); b=str(ref); row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(cur[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=cur
    return row[-1]/max(1,len(b))

def route_state(q,context):
    # Fixed features; never uses correct answer or measured future latency.
    return ('long' if len(context.split())>120 else 'short')+'_'+('whyhow' if re.match(r'\s*(why|how)\b',q,re.I) else 'other')

def learn_bandit(rows,penalty=.025):
    buckets={}
    for r in rows:
        state=route_state(r['question'],r['context']); b=buckets.setdefault(state,{})
        for action,v in r['actions'].items():
            b.setdefault(action,[]).append(float(v['f1'])-penalty*float(v['seconds']))
    return {s:max(b,key=lambda a:np.mean(b[a])) for s,b in buckets.items() if b}
