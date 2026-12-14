import json
import pytest
from omnimind.cloud_inference import result, metadata, parse_result, MODELS

@pytest.mark.parametrize('raw', ['```json\n{"a":3,"b":10}\n```','{"a":true,"b":10}','{"a":20,"b":10}','{"a":3,"b":10,"c":1}'])
def test_invalid(raw):
    assert parse_result('vlm',raw) is None

def test_hybrid_not_using_expected_values():
    r=result('vlm',3,10,'{"a":3,"b":11}')
    assert r['exact_match'] is False
    assert r['generated_report']=={'sum':14,'largest':11,'parity':'even'}
    assert not r['report_exact_match']

def test_qwen():
    assert result('qwen',3,10,'{"sum":13,"largest":10,"parity":"odd"}')['exact_match']
    assert not result('qwen',3,10,'{"sum":13,"largest":10,"parity":"even"}')['exact_match']

def test_missing(tmp_path):
    with pytest.raises(ValueError,match='Missing'):
        metadata('qwen',tmp_path)

def test_metadata(tmp_path):
    folder,model=MODELS['qwen']; p=tmp_path/'cloud_runs'/folder; a=p/'adapter'; a.mkdir(parents=True)
    (a/'adapter_model.safetensors').write_bytes(b'fixture-not-a-model')
    (a/'tokenizer_config.json').write_text('{}')
    (a/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':model,'peft_type':'LORA'}))
    (p/'evaluation.json').write_text(json.dumps({'model':model,'revision':'a'*40}))
    assert metadata('qwen',tmp_path)[2]=='a'*40
    (p/'evaluation.json').write_text(json.dumps({'model':model,'revision':'main'}))
    with pytest.raises(ValueError,match='immutable'):
        metadata('qwen',tmp_path)
