"""Measure 28x28 CNN across NumPy, ONNX Runtime FP32/INT8 and OpenVINO CPU.
No automatic claim that compressed models are faster. Same fixed test subset.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from research.train_mnist import CNN,get_data
from omnimind.vision28 import load_bundle,logits28


def measure(fn,x,y,reference=None):
    for q in x[:15]: fn(q[None])
    durations=[]
    for q in x[:200]:
        t=time.perf_counter_ns(); fn(q[None]); durations.append((time.perf_counter_ns()-t)/1e6)
    pred=np.concatenate([fn(q).argmax(1) for q in np.array_split(x,max(1,(len(x)+31)//32))])
    result = {'status':'measured','accuracy':float((pred==y).mean()),
              'mean_ms':float(np.mean(durations)),'p50_ms':float(np.percentile(durations,50)),
              'p95_ms':float(np.percentile(durations,95)),'test_images':len(x),'timed_calls':len(durations)}
    if reference is not None:
        result['agreement_with_numpy_fp32'] = float((pred == reference).mean())
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,default=Path('artifacts_mnist28'))
    p.add_argument('--output',type=Path,default=Path('artifacts_optimization')); p.add_argument('--test-count',type=int,default=1000); args=p.parse_args()
    if args.output.exists(): raise SystemExit('Output exists. Use a different --output or retain the old report.')
    torch.set_num_threads(2)
    a,_=load_bundle(args.source); x,y,xt,yt=get_data()
    _,va=train_test_split(np.arange(len(y)),test_size=5000,random_state=42,stratify=y)
    if not 10<=args.test_count<=len(yt): raise SystemExit('Invalid test-count.')
    ids=np.random.default_rng(42).choice(len(yt),args.test_count,replace=False)
    test=xt[ids].astype(np.float32)[:,None]/255; labels=yt[ids]
    calibration=x[va[:256]].astype(np.float32)[:,None]/255
    out=args.output; out.mkdir(parents=True)
    model=CNN().eval()
    with torch.no_grad():
        for name in ('c1','c2','fc'):
            layer=getattr(model,name); layer.weight.copy_(torch.from_numpy(a[name+'w'])); layer.bias.copy_(torch.from_numpy(a[name+'b']))
    baseline=lambda q:logits28('cnn',q,a)
    reference = np.concatenate([baseline(batch).argmax(1) for batch in np.array_split(test, max(1, (len(test)+31)//32))])
    result={'numpy_fp32':measure(baseline,test,labels)}
    print('NumPy:',result['numpy_fp32'],flush=True)
    fp=out/'cnn28.onnx'; iq=out/'cnn28_int8.onnx'
    def fail(name,e):
        result[name]={'status':'not measured: '+type(e).__name__+': '+str(e)[:250]}
        print(name,result[name]['status'],flush=True)
    try:
        import onnxruntime as ort
        import onnx
        torch.onnx.export(model,torch.zeros((1,1,28,28)),str(fp),input_names=['pixels'],output_names=['logits'],dynamic_axes={'pixels':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
        onnx.checker.check_model(str(fp))
        def session(path):
            so=ort.SessionOptions(); so.intra_op_num_threads=2; so.inter_op_num_threads=1
            return ort.InferenceSession(str(path),sess_options=so,providers=['CPUExecutionProvider'])
        sess=session(fp); fn=lambda q:sess.run(None,{'pixels':q})[0]
        np.testing.assert_allclose(fn(test[:16]),baseline(test[:16]),rtol=2e-4,atol=2e-4)
        result['onnx_fp32']={**measure(fn,test,labels,reference),'file_bytes':fp.stat().st_size,'parity':'passed'}
        print('ONNX FP32:',result['onnx_fp32'],flush=True)
    except Exception as e: fail('onnx_fp32',e)
    if result['onnx_fp32']['status']=='measured':
        try:
            from onnxruntime.quantization import CalibrationDataReader,quantize_static,QuantFormat,QuantType
            class Reader(CalibrationDataReader):
                def __init__(self): self.rewind()
                def get_next(self): return next(self.it,None)
                def rewind(self): self.it=iter({'pixels':q} for q in np.array_split(calibration,16))
            quantize_static(str(fp),str(iq),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True)
            qs=session(iq); result['onnx_int8']={**measure(lambda q:qs.run(None,{'pixels':q})[0],test,labels,reference),'file_bytes':iq.stat().st_size}
            result['onnx_int8']['compression_vs_onnx_fp32'] = fp.stat().st_size / iq.stat().st_size
            result['onnx_int8']['accuracy_delta_vs_onnx_fp32'] = result['onnx_int8']['accuracy'] - result['onnx_fp32']['accuracy']
            print('ONNX INT8:',result['onnx_int8'],flush=True)
        except Exception as e: fail('onnx_int8',e)
        try:
            import openvino as ov
            core=ov.Core(); compiled=core.compile_model(str(fp),'CPU',{'INFERENCE_NUM_THREADS':2,'PERFORMANCE_HINT':'LATENCY','INFERENCE_PRECISION_HINT':'f32'})
            fn=lambda q:np.asarray(compiled([q])[compiled.output(0)])
            np.testing.assert_allclose(fn(test[:16]),baseline(test[:16]),rtol=3e-4,atol=3e-4)
            result['openvino_fp32']={**measure(fn,test,labels,reference),'parity':'passed'}
            print('OpenVINO:',result['openvino_fp32'],flush=True)
        except Exception as e: fail('openvino_fp32',e)
    else:
        for name in ('onnx_int8','openvino_fp32'): result[name]={'status':'not measured: FP32 export failed'}
    report={'scope':'Same fixed official MNIST test subset, 200 warmed single-image calls per backend (or fewer if test subset smaller); CPU only. Calibration from validation, not test. Models not automatically switched.',
            'platform':platform.platform(),'processor':platform.processor(),'threads':2,'source':str(args.source),'backends':result}
    report['sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (fp, iq) if path.is_file()}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); print('Saved:',out/'report.json',flush=True)

if __name__=='__main__': main()
