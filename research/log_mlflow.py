"""Optional import of actual recorded metrics into a local MLflow experiment."""
import json
from pathlib import Path

def main():
    import mlflow
    a=Path('artifacts'); v=json.loads((a/'vision_report.json').read_text()); l=json.loads((a/'language_report.json').read_text())
    mlflow.set_tracking_uri('sqlite:///mlruns.db'); mlflow.set_experiment('OmniMind CPU evidence')
    with mlflow.start_run(run_name='bundled-real-vision-and-transformer-results'):
        mlflow.log_params({'seed':v['seed'],'vision_train':v['split']['train'],'vision_test':v['split']['test'],'language_base_parameters':l['architecture']['base_parameters'],'lora_rank':l['architecture']['rank'],'source':'imported_bundled_experiment'})
        for n,m in v['models'].items(): mlflow.log_metrics({n+'_accuracy':m['accuracy'],n+'_macro_f1':m['macro_f1']})
        for phase in ('before','after'):
            for task,m in l[phase].items(): mlflow.log_metric(f'{phase}_{task}_exact_match',m['exact_match'])
        for e in v['history']['cnn']: mlflow.log_metric('cnn_train_loss',e['train_loss'],step=e['epoch'])
        for e in l['history']['lora']: mlflow.log_metric('lora_loss',e['loss'],step=e['epoch'])
        mlflow.log_artifacts(str(a),'source_evidence')
        print('Imported existing evidence; no model retraining performed.')
if __name__=='__main__':main()
