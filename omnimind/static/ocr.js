'use strict';
const $=id=>document.getElementById(id), canvas=$('ocr-canvas'), ctx=canvas.getContext('2d');
const labels={single:'Draw one digit (0–9), centered.',multi:'Draw up to 12 digits with visible spaces. Example: 0427.',sequence:'Draw 1–8 digits in one line, including touching digits. Experimental.',equation:'Write an integer expression such as 12+34 or 6×7=. Verify before calculating.',text:'Write or upload a single line of English handwriting. Not a full-page reader.'};
let drawing=false, ink=false, revision=0, uploaded=null, uploadImage=null, busy=false;
const pct=x=>x==null?'N/A':`${(100*x).toFixed(2)}%`;
function element(tag,text,cls){const e=document.createElement(tag); if(text!=null)e.textContent=text;if(cls)e.className=cls;return e;}
function error(e){$('error').hidden=false;$('error').textContent=e.message||String(e);}
function invalidate(){revision++;$('error').hidden=true;$('decision').textContent='—';$('candidate').textContent='';$('warning').textContent='';$('details').replaceChildren();$('digits').replaceChildren();$('math').hidden=true;$('answer').textContent='';$('boxes').getContext('2d').clearRect(0,0,960,280);$('status').textContent='Ready for current input.';}
function clear(){invalidate();drawing=false;ink=false;uploaded=null;uploadImage=null;ctx.fillStyle='#fff';ctx.fillRect(0,0,960,280);}
clear();$('hint').textContent=labels[$('mode').value];$('mode').onchange=()=>{invalidate();$('hint').textContent=labels[$('mode').value];};$('clear').onclick=clear;
function xy(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];}
canvas.onpointerdown=e=>{if(uploaded)clear();invalidate();ink=drawing=true;canvas.setPointerCapture(e.pointerId);ctx.strokeStyle=ctx.fillStyle='#111';ctx.lineCap=ctx.lineJoin='round';ctx.lineWidth=Number($('stroke').value);const [x,y]=xy(e);ctx.beginPath();ctx.arc(x,y,ctx.lineWidth/2,0,Math.PI*2);ctx.fill();ctx.beginPath();ctx.moveTo(x,y);};
canvas.onpointermove=e=>{if(drawing){ctx.lineTo(...xy(e));ctx.stroke();}};
for(const t of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(t,()=>drawing=false);
function fitted(im){const s=Math.min(960/im.width,280/im.height);return [(960-im.width*s)/2,(280-im.height*s)/2,im.width*s,im.height*s,s];}
$('upload').onchange=async e=>{
    const file=e.target.files[0];
    e.target.value='';
    if(!file)return;
    clear();
    const rev=revision;
    try{
        if(file.size>700000||!['image/png','image/jpeg','image/webp'].includes(file.type)){
            throw Error('Choose PNG/JPEG/WebP below 700 KB.');
        }
        const data=await new Promise((resolve,reject)=>{
            const reader=new FileReader();
            reader.onload=()=>resolve(reader.result);
            reader.onerror=()=>reject(Error('Could not read image.'));
            reader.readAsDataURL(file);
        });
        const image=new Image();
        image.src=data;
        try{await image.decode();}catch{throw Error('Image decoding failed.');}
        if(rev!==revision)return;
        if(image.width*image.height>1048576)throw Error('Image exceeds 1,048,576 pixels. Crop it first.');
        ctx.drawImage(image,...fitted(image).slice(0,4));
        uploaded=data;
        uploadImage=image;
        ink=true;
        $('status').textContent='Image ready for recognition.';
    }catch(e){if(rev===revision)error(e);}
};
$('download').onclick=()=>{const a=element('a');a.href=canvas.toDataURL('image/png');a.download='ocr-input.png';a.click();};
async function api(path,body){const r=await fetch(path,{cache:'no-store',...(body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})});const d=await r.json();if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:`HTTP ${r.status}`);return d;}
function table(headers,rows){const t=element('table',null,'ocr-table');const h=element('thead'),hr=element('tr');headers.forEach(x=>hr.append(element('th',x)));h.append(hr);t.append(h);const b=element('tbody');for(const row of rows){const tr=element('tr');row.forEach(x=>tr.append(element('td',String(x))));b.append(tr);}t.append(b);return t;}
function showDigits(digits){const c=$('boxes').getContext('2d');c.drawImage(canvas,0,0);const [ox,oy,,,s]=uploadImage?fitted(uploadImage):[0,0,0,0,1];c.lineWidth=3;c.font='18px Segoe UI';for(const [i,d] of digits.entries()){const [x,y,r,b]=d.box;c.strokeStyle=d.accepted?'#0d997a':'#df7935';c.strokeRect(ox+x*s,oy+y*s,(r-x)*s,(b-y)*s);const card=element('div',null,'response-card');card.append(element('strong',`Digit ${i+1}: ${d.accepted?d.prediction:'uncertain'} (candidate ${d.candidate})`));const p=element('canvas',null,'glyph');p.width=p.height=112;const pc=p.getContext('2d');d.pixels.forEach((row,y)=>row.forEach((v,x)=>{const g=Math.round(255*(1-v));pc.fillStyle=`rgb(${g},${g},${g})`;pc.fillRect(x*4,y*4,4,4);}));card.append(p,table(['Model','Candidate','Score'],d.models.map(m=>[m.name,m.prediction,pct(m.score)])));if(d.reasons.length)card.append(element('p',d.reasons.join('; '),'muted'));$('digits').append(card);}}
$('recognize').onclick=async()=>{if(busy)return;if(!ink){error(Error('Draw or upload handwriting first.'));return;}invalidate();const rev=revision;const mode=$('mode').value;busy=true;$('recognize').disabled=true;$('status').textContent='Analyzing on CPU…';try{const d=await api('/api/ocr/recognize',{mode,image:uploaded||canvas.toDataURL('image/png')});if(rev!==revision)return;$('decision').textContent=d.accepted?String(d.prediction):(mode==='text'?'Review transcription':'Uncertain');$('candidate').textContent=`Candidate: ${d.display??d.candidate??'(empty)'}`;$('warning').textContent=d.warning;$('status').textContent=`Completed in ${d.latency_ms} ms`;if(d.score!=null)$('details').append(element('p',`CTC character score: ${pct(d.score)} (not calibrated)`));if(d.digits)showDigits(d.digits);if(mode==='equation'){$('math').hidden=false;$('expression').value=d.candidate||'';}}catch(e){if(rev===revision){error(e);$('status').textContent='Recognition failed.';}}finally{busy=false;$('recognize').disabled=false;}};
$('expression').oninput=()=>{$('answer').textContent='';};$('calculate').onclick=async()=>{const value=$('expression').value,rev=revision;$('calculate').disabled=true;try{const r=await api('/api/ocr/calculate',{expression:value});if(rev===revision&&value===$('expression').value)$('answer').textContent=`${r.expression} = ${r.exact}`;}catch(e){if(rev===revision&&value===$('expression').value)$('answer').textContent=e.message;}finally{$('calculate').disabled=false;}};
async function refresh(){try{const [s,b]=await Promise.all([api('/api/ocr/status'),api('/api/ocr/benchmarks')]);$('ready').textContent=`Digits: ${s.digit==='not_prepared'?'pending':'files present'} · Sequence: ${s.sequence==='not_prepared'?'pending':'files present'} · Text: ${s.text==='not_prepared'?'pending':'files present'}`;const root=$('bench');root.replaceChildren();root.append(element('h4','MNIST classifiers'));if(b.mnist){root.append(table(['Model','Accuracy','Macro F1'],Object.entries(b.mnist.models).map(([k,v])=>[k,pct(v.accuracy),v.macro_f1.toFixed(4)])),element('p',`Acceptance coverage: ${pct(b.mnist.rejection_policy.coverage)} | Accepted accuracy: ${pct(b.mnist.rejection_policy.accepted_accuracy)}`,'muted'));}else root.append(element('p','Not trained or report invalid.','muted'));root.append(element('h4','CRNN sequence evaluation'));if(b.sequence){root.append(element('p',b.sequence.scope,'muted'),table(['Group','Exact match','Character error rate','Samples'],Object.entries(b.sequence.test).map(([k,v])=>[k,pct(v.exact_match),pct(v.cer),v.n])));}else root.append(element('p','Not trained or report invalid.','muted'));root.append(element('h4','CPU optimization'));if(b.optimization){root.append(element('p',b.optimization.scope,'muted'),table(['Backend','Accuracy','P50 ms','P95 ms','Status'],Object.entries(b.optimization.backends).map(([k,v])=>[k,pct(v.accuracy),v.p50_ms?.toFixed(3)??'—',v.p95_ms?.toFixed(3)??'—',v.status])));}else root.append(element('p','Not benchmarked.','muted'));root.append(element('p','TrOCR pretrained integration: no local handwriting accuracy benchmark yet.','muted'));}catch(e){error(e);}}$('refresh').onclick=refresh;refresh();
