"""Compare held-out photo preprocessing and CPU engines using fixed labelled manifests."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from omnimind.realworld_worker import load_photo, photo_pixels, torch_cpu

VIEWS = {'bilinear': (False, False), 'bicubic': (True, False),
         'bilinear_flip': (False, True), 'bicubic_flip': (True, True)}


def samples(folder):
    rows = json.loads((folder/'samples.json').read_text(encoding='utf-8'))
    return [(folder/row['file'], row['label']) for row in rows]


def inputs(rows, variant, edge=96):
    cubic, flip = VIEWS[variant]
    batch = []
    for file, _ in rows:
        with Image.open(file) as image:
            pixels = photo_pixels(image, bicubic=cubic, edge=edge)
            batch.append(np.stack([pixels, pixels[:,:,::-1]]) if flip else pixels[None])
    return np.stack(batch)


def evaluate(fn, pixels, labels, reference=None):
    guesses, latency = [], []
    for row in pixels[:6]:
        fn(row)
    for row in pixels:
        start = time.perf_counter_ns()
        guesses.append(int(np.asarray(fn(row)).mean(axis=0).argmax()))
        latency.append((time.perf_counter_ns()-start)/1e6)
    guesses = np.asarray(guesses)
    info = {'n':len(labels),'correct':int((guesses==labels).sum()),'accuracy':float((guesses==labels).mean()),
            'p50_ms':float(np.median(latency)), 'p95_ms':float(np.percentile(latency,95))}
    if reference is not None:
        info['prediction_agreement'] = float((guesses==reference).mean())
    return info, guesses


def int4_head(source, target):
    """Lower the linear head to MatMul so ORT can pack its constant weights."""
    import onnx
    from onnx import helper, numpy_helper
    from onnxruntime.quantization import QuantFormat
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer as Quantizer,
        )
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import (
            DefaultWeightOnlyQuantConfig, MatMul4BitsQuantizer as Quantizer,
        )

    model = onnx.load(source)
    weights = {entry.name:entry for entry in model.graph.initializer}
    replacements = []
    for node in model.graph.node:
        attrs = {attr.name:helper.get_attribute_value(attr) for attr in node.attribute}
        if node.op_type!='Gemm' or len(node.input)!=3 or node.input[1] not in weights:
            replacements.append(node)
            continue
        if attrs.get('transA',0) or attrs.get('alpha',1)!=1 or attrs.get('beta',1)!=1:
            raise ValueError('Unsupported Gemm layout for 4-bit head export.')
        matrix = numpy_helper.to_array(weights[node.input[1]])
        weight_name, mm_out = node.output[0]+'_matmul_weight', node.output[0]+'_matmul'
        model.graph.initializer.append(numpy_helper.from_array(matrix.T.copy() if attrs.get('transB',0) else matrix, weight_name))
        replacements.extend((helper.make_node('MatMul',[node.input[0],weight_name],[mm_out],name=mm_out),
                             helper.make_node('Add',[mm_out,node.input[2]],list(node.output))))
    del model.graph.node[:]
    model.graph.node.extend(replacements)
    needed = {value for node in replacements for value in node.input}
    retained = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    config = DefaultWeightOnlyQuantConfig(block_size=32,is_symmetric=True,quant_format=QuantFormat.QOperator)
    quantizer = Quantizer(model,algo_config=config)
    quantizer.process()
    converted = quantizer.model.model
    count = sum(node.op_type=='MatMulNBits' for node in converted.graph.node)
    if not count:
        raise ValueError('No linear head matrices were quantized.')
    quantizer.model.save_model_to_file(str(target),False)
    return count


def run(validation, heldout, output):
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    torch = torch_cpu()
    model, metadata = load_photo()
    train_rows, test_rows = samples(validation), samples(heldout)
    if {p.read_bytes() for p,_ in train_rows}.intersection(p.read_bytes() for p,_ in test_rows):
        raise ValueError('Selection and evaluation images overlap.')
    baseline = 'bilinear'

    def torch_infer(x):
        with torch.inference_mode():
            return model(torch.from_numpy(x)).numpy()

    train_pixels = {view:inputs(train_rows,view) for view in VIEWS}
    test_pixels = {view:inputs(test_rows,view) for view in VIEWS}
    train_labels, test_labels = (np.array([y for _,y in rows]) for rows in (train_rows,test_rows))
    val = {view:evaluate(torch_infer,data,train_labels)[0] for view,data in train_pixels.items()}
    selected = max(val, key=lambda key:val[key]['accuracy'])
    base_metrics,_ = evaluate(torch_infer,test_pixels[baseline],test_labels)
    fp_metrics, reference = evaluate(torch_infer,test_pixels[selected],test_labels)
    output.mkdir(parents=True, exist_ok=False)
    fp = output/'photo_fp32.onnx'
    quant = output/'photo_int8.onnx'
    torch.onnx.export(model,torch.zeros(1,3,96,96),str(fp),input_names=['pixels'],output_names=['logits'],
                      dynamic_axes={'pixels':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
    onnx.checker.check_model(str(fp))

    def ort_runner(path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        session = ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        return lambda x:session.run(None,{'pixels':np.ascontiguousarray(x)})[0]

    fp_ort = ort_runner(fp)
    np.testing.assert_allclose(fp_ort(test_pixels[selected][0]),torch_infer(test_pixels[selected][0]),atol=1e-4,rtol=1e-4)
    benchmarks = {'torch_baseline':base_metrics, 'torch_selected':fp_metrics,
                  'onnx_fp32':evaluate(fp_ort,test_pixels[selected],test_labels,reference)[0]}

    class Calibration(CalibrationDataReader):
        def __init__(self):
            self.values = iter(train_pixels[selected])

        def get_next(self):
            row = next(self.values, None)
            return {'pixels':row} if row is not None else None

    try:
        quantize_static(str(fp),str(quant),Calibration(),quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,per_channel=True)
        benchmarks['onnx_int8'] = evaluate(ort_runner(quant),test_pixels[selected],test_labels,reference)[0]
    except (ValueError,RuntimeError,ImportError) as exc:
        benchmarks['onnx_int8'] = {'error':str(exc)}
    try:
        int4 = output/'photo_int4_head.onnx'
        replaced = int4_head(fp,int4)
        benchmarks['onnx_int4_head'] = {
            **evaluate(ort_runner(int4),test_pixels[selected],test_labels,reference)[0],
            'int4_matmul_count':replaced,
        }
    except (ValueError,RuntimeError,ImportError) as exc:
        benchmarks['onnx_int4_head'] = {'error':str(exc)}
    try:
        from openvino import Core
        session = Core().compile_model(str(fp),'CPU',{'INFERENCE_NUM_THREADS':2,'INFERENCE_PRECISION_HINT':'f32'})
        benchmarks['openvino_fp32'] = evaluate(lambda x:session([x])[session.output(0)],test_pixels[selected],test_labels,reference)[0]
    except (ValueError,RuntimeError,ImportError) as exc:
        benchmarks['openvino_fp32'] = {'error':str(exc)}
    report = {'model':metadata['architecture'],'dataset':'CIFAR-10 official test, disjoint fixed slices for preprocessing selection and evaluation',
              'selection_n':len(train_rows),'selected_preprocessing':selected,'selection':val,'heldout':benchmarks,
              'engines':{file.name:{'bytes':file.stat().st_size,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
                         for file in output.glob('*.onnx')},'threads':2,'runtime':ort.__version__}
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation',type=Path)
    parser.add_argument('heldout',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.validation,args.heldout,args.output),indent=2))


if __name__=='__main__':
    main()
