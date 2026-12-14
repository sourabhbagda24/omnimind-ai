"""Bounded image decoding and classical computer vision. Single handwritten digit only."""
import base64,binascii,io
import numpy as np
from PIL import Image,ImageDraw,UnidentifiedImageError
from scipy import ndimage
MAX_IMAGE_BYTES=700_000; MAX_PIXELS=1_048_576
Image.MAX_IMAGE_PIXELS=MAX_PIXELS

def decode_image(data):
    if len(data)>1_000_000: raise ValueError('Image payload too large')
    if data.startswith('data:'):
        header,sep,data=data.partition(',')
        if not sep or header not in ('data:image/png;base64','data:image/jpeg;base64','data:image/webp;base64'): raise ValueError('Use PNG, JPEG or WebP')
    try: raw=base64.b64decode(data,validate=True)
    except (ValueError,binascii.Error) as e: raise ValueError('Invalid base64 image') from e
    if len(raw)>MAX_IMAGE_BYTES: raise ValueError('Image exceeds 700 KB')
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format not in ('PNG','JPEG','WEBP') or img.width*img.height>MAX_PIXELS or getattr(img,'n_frames',1)!=1: raise ValueError('Unsupported image dimensions or format')
            img.load(); rgba=img.convert('RGBA'); bg=Image.new('RGBA',rgba.size,'white'); bg.alpha_composite(rgba); return bg.convert('RGB')
    except (OSError,UnidentifiedImageError,Image.DecompressionBombError,Image.DecompressionBombWarning) as e: raise ValueError('Invalid or oversized image') from e

def preprocess(image):
    gray=np.asarray(image.convert('L'),dtype=np.float32)/255
    edge=np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]]; gray=1-gray if np.median(edge)>.5 else gray
    gray=np.clip(gray-np.median(np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]]),0,1)
    mask=gray>.2; coords=np.argwhere(mask)
    if len(coords)<4 or gray.max()<.22 or mask.mean()>.85: raise ValueError('No distinct handwritten digit found. Use one high-contrast digit.')
    labels,count=ndimage.label(mask); sizes=np.bincount(labels.ravel())[1:]; count=int(np.sum(sizes>=max(3,.04*len(coords))))
    y0,x0=coords.min(0); y1,x1=coords.max(0)+1; crop=gray[y0:y1,x0:x1]; h,w=crop.shape
    # UCI digits occupy most of an 8x8 field. Fit to 8 high x 6 wide, center.
    scale=min(8/h,6/w); nh=max(1,round(h*scale)); nw=max(1,round(w*scale)); im=Image.fromarray(np.rint(crop*255).astype('uint8')).resize((nw,nh),Image.Resampling.BILINEAR)
    canvas=np.zeros((8,8),np.float32); a=(8-nh)//2; b=(8-nw)//2; canvas[a:a+nh,b:b+nw]=np.asarray(im,dtype=np.float32)/255
    return canvas,{'bounding_box':[int(x0),int(y0),int(x1),int(y1)],'connected_components':count,'ink_fraction':float(mask.mean()),'warning':'External drawings are out-of-distribution; accuracy is not established.'}

def png_data(im):
    out=io.BytesIO(); im.save(out,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()

CHART_SIZE=(256,192); BASE=163; COLOR=(29,115,190); X=(50,160); BAR_WIDTH=34; STEP=7

def chart(a,b):
    im=Image.new('RGB',CHART_SIZE,'white'); d=ImageDraw.Draw(im); d.text((12,8),'OmniMind template | units',fill=(0,0,0)); d.line((29,20,29,BASE+1,240,BASE+1),fill=(40,40,40),width=1)
    for i in range(20):
        y=BASE-i*STEP; d.line((25,y,28,y),fill=(90,90,90));
        if i%5==0: d.text((4,y-5),str(i),fill=(0,0,0))
    for x,n,label in zip(X,(a,b),('A','B')):
        if n: d.rectangle((x,BASE-n*STEP,x+BAR_WIDTH-1,BASE-1),fill=COLOR)
        d.text((x+12,BASE+7),label,fill=(0,0,0))
    return im

def read_chart(im):
    if im.size!=CHART_SIZE: raise ValueError('Use a 256x192 OmniMind PNG template from Chart Reasoning.')
    rgb=np.asarray(im.convert('RGB')); mask=np.all(rgb==COLOR,axis=2); found=[]; allowed=np.zeros(mask.shape,bool)
    for x in X:
        col=mask[:,x:x+BAR_WIDTH]; rows=np.where(col.all(1))[0]; n=len(rows)
        if n%STEP or n//STEP>19 or (n and not np.array_equal(rows,np.arange(BASE-n,BASE))): raise ValueError('Chart bars do not match template geometry')
        if col.sum()!=n*BAR_WIDTH: raise ValueError('Unexpected bar pixels')
        if n: allowed[BASE-n:BASE,x:x+BAR_WIDTH]=True
        found.append(n//STEP)
    if not np.array_equal(allowed,mask): raise ValueError('Unexpected chart pixels')
    # Exact canonical raster check: no arbitrary charts or altered labels accepted.
    if not np.array_equal(rgb,np.asarray(chart(*found))): raise ValueError('Not an unmodified OmniMind chart template')
    return found
