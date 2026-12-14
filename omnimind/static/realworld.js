'use strict';
const $=id=>document.getElementById(id);
const tasks={detect:['Object detection','Detect COCO objects in a real photo, with bounding boxes and confidence scores. Pretrained SSDLite.'],photo:['Real photo classifier','Optional CIFAR-10 transfer-trained MobileNetV3 classifier. Train and import model first.'],ocr:['Document OCR','Read full-page printed images or PDF (up to 12 pages). Uses PDF text layer when available; OCR for scanned pages.'],rag:['Document RAG','Ask questions about your document using BM25 + semantic retrieval and page evidence.'],summary:['Summarization','Summarize pasted text or uploaded document using frozen Qwen. First 6000 characters only.'],qa:['Contextual LLM QA','Ask a question about supplied text using Qwen or the separately trained SQuAD adapter.'],caption:['Image caption','Describe a real image using pretrained SmolVLM, not the synthetic chart adapter.'],vqa:['Visual QA','Ask a question about a real image. Pretrained SmolVLM; responses may be wrong.'],chartqa:['Real chart QA','Use the optional separately trained ChartQA adapter (not synthetic charts).'],textvqa:['Scene-text QA','Use the optional TextVQA-trained SmolVLM adapter for questions about text in real photos.'],news:['News / topic classification','Classify real discussion text into six topic categories using locally trained TF-IDF + logistic regression.'],wine:['Tabular ML','Predict the UCI Wine dataset class from 13 numeric chemical measurements. Compare logistic regression and MLP.']};
let task='detect',last=null,statusData={},revision=0,previewUrl=null,busy=false,activeRequest=null;
function show(id,v){$(id).hidden=!v;}
function clearResult(){revision++;activeRequest?.abort();last=null;$('answer').textContent='';$('sources').replaceChildren();$('raw').textContent='{}';$('elapsed').textContent='No inference yet.';show('outputImage',false);show('error',false);$('save').disabled=true;}
function wineDescription(){const r=statusData.wine?.report;$('description').textContent=tasks.wine[1]+(r?.features?' Feature order: '+r.features.join(', '):'');}
function choose(t){task=t;clearResult();for(const b of $('tasks').children)b.classList.toggle('active',b.dataset.task===t);$('taskTitle').textContent=tasks[t][0];$('description').textContent=tasks[t][1];show('fileField',['detect','ocr','rag','summary','caption','vqa','chartqa','textvqa','photo'].includes(t));show('textField',['rag','summary','qa','news','wine'].includes(t));show('questionField',['rag','qa','vqa','chartqa','textvqa'].includes(t));show('backendField',['rag','qa'].includes(t));show('hybridField',t==='rag');show('forceField',['ocr','rag','summary'].includes(t));show('thresholdField',t==='detect');show('referenceField',t==='ocr');show('example',t==='wine');show('preview',!$('fileField').hidden&&!!previewUrl);$('run').disabled=busy;
for(const o of $('backend').options)o.disabled=t==='qa'&&['auto','extractive'].includes(o.value);if(t==='qa'&&['auto','extractive'].includes($('backend').value))$('backend').value='qwen';if(t==='rag'&&$('backend').value==='qwen')$('backend').value='extractive';
if(t==='wine')wineDescription();}
for(const [t,v] of Object.entries(tasks)){const b=document.createElement('button');b.textContent=v[0];b.dataset.task=t;b.onclick=()=>choose(t);$('tasks').append(b);}
$('file').onchange=()=>{clearResult();const f=$('file').files[0];$('fileName').textContent=f?`${f.name} (${Math.round(f.size/1024)} KB)`:'No file selected';if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=f&&f.type.startsWith('image/')?URL.createObjectURL(f):null;if(previewUrl)$('preview').src=previewUrl;show('preview',!!previewUrl&&!$('fileField').hidden);};
for(const id of ['text','question','backend','hybrid','force','threshold','reference'])$(id).addEventListener(['text','question','reference'].includes(id)?'input':'change',clearResult);
function fail(e){$('error').textContent=e.message||String(e);show('error',true);}
async function jsonFetch(path,options={}){const r=await fetch(path,{cache:'no-store',...options});const data=await r.json();if(!r.ok)throw Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail||data));return data;}
async function readFile(f){if(f.size>8*1024*1024)throw Error('File exceeds 8 MiB');return new Promise((resolve,reject)=>{const r=new FileReader();r.onerror=()=>reject(Error('File read failed'));r.onload=()=>resolve(String(r.result).split(',')[1]);r.readAsDataURL(f);});}
function render(result){const r=result.result;last=result;$('raw').textContent=JSON.stringify({...r,image:r.image?'[annotated PNG available above]':undefined},null,2);$('elapsed').textContent=`Total worker time: ${(result.worker_elapsed_ms/1000).toFixed(2)} sec`;if(r.image){$('outputImage').src=r.image;show('outputImage',true);}
let text=r.answer??r.summary??r.text;if(r.detections)text=r.detections.length?r.detections.map(x=>`${x.label}: ${(x.score*100).toFixed(1)}%`).join('\n'):'No detections above threshold';if(r.predictions)text=Object.entries(r.predictions).map(([k,v])=>`${k}: ${v.label} (${(v.score*100).toFixed(1)}%)`).join('\n');$('answer').textContent=text??r.reason??'See detailed output';
for(const s of r.sources||[]){const div=document.createElement('div');div.className='source';const h=document.createElement('strong');h.textContent=`Page ${s.page} · chunk ${s.id}`;const p=document.createElement('p');p.textContent=s.text;div.append(h,p);$('sources').append(div);}$('save').disabled=false;}
async function streamResult(body, signal, revisionAtStart) {
    const response = await fetch('/real-world/api/stream', {
        method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body), signal,
    });
    if (!response.ok) {
        const error = await response.json();
        throw Error(typeof error.detail === 'string' ? error.detail : JSON.stringify(error.detail));
    }
    if (!response.body) throw Error('Response stream is unavailable.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = '';
    try {
        for (;;) {
            const {value, done} = await reader.read();
            pending += decoder.decode(value, {stream:!done});
            const lines = pending.split('\n');
            pending = lines.pop();
            for (const line of lines) {
                const {type,data} = JSON.parse(line);
                if (type === 'result') return data;
                if (type === 'error') throw Error(data.detail);
                if (revisionAtStart !== revision) continue;
                if (type === 'status') $('progress').textContent = data;
                if (type === 'token') $('answer').append(document.createTextNode(data));
            }
            if (done) throw Error('The response ended before the result arrived.');
        }
    } finally {
        await reader.cancel().catch(() => {});
    }
}

$('run').onclick=async()=>{
    if(busy)return;
    clearResult();
    const rev=revision,t=task, request=new AbortController();
    activeRequest=request;
    busy=true;
    $('run').disabled=true;
    $('progress').textContent='Preparing input…';
    try{
        const f=$('file').files[0];
        const useFile=!$('fileField').hidden&&f;
        const b={task:t,text:$('textField').hidden?'':$('text').value,question:$('questionField').hidden?'':$('question').value,backend:$('backend').value,hybrid:$('hybrid').checked,force_ocr:$('force').checked,threshold:Number($('threshold').value),reference:$('referenceField').hidden?'':$('reference').value,filename:useFile?f.name:'input',file:useFile?await readFile(f):null};
        const result=await streamResult(b, request.signal, rev);
        if(rev===revision)render(result);
    }catch(e){
        if(rev===revision&&e.name!=='AbortError'){
            $('answer').textContent='';
            fail(e);
        }
    }finally{
        activeRequest=null;
        busy=false;
        $('run').disabled=false;
        $('progress').textContent='';
    }
};
$('save').onclick=()=>{if(!last)return;const blob=new Blob([JSON.stringify(last,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='omnimind-realworld-result.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('example').onclick=()=>{const x=statusData.wine?.report?.example_features;if(x){$('text').value=x.join(', ');clearResult();}else fail(Error('Train the tabular model first'));};
async function status(){try{statusData=await jsonFetch('/real-world/api/status');const registry=document.createDocumentFragment();for(const [k,v] of Object.entries(statusData)){const d=document.createElement('details');const s=document.createElement('summary');s.textContent=`${k.toUpperCase()} — ${v.status.replaceAll('_',' ')}`;d.append(s);if(v.report||v.detail){d.addEventListener('toggle',()=>{const p=document.createElement('pre');p.textContent=v.report?JSON.stringify(v.report,null,2):v.detail;d.append(p);},{once:true});}registry.append(d);}$('registry').replaceChildren(registry);if(task==='wine')wineDescription();}catch(e){fail(e);}}
$('refresh').onclick=status;choose(task);status();
