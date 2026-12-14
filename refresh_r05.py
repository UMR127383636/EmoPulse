# -*- coding: utf-8 -*-
"""Refresh the handoff using the included R05 weights. No training or LDA refit."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, time, shutil

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'R05_delivery_manifest.json'
LABELS=['angry','fear','happy','neutral','sad','surprise']

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(p)

def main():
    raise SystemExit("Historical refresh disabled. Use rebuild_timeline_bert.py or explicit BERT CLI for new text.")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',type=Path,help='Optional original R05 test_predictions.csv for exact per-row comparison')
    ap.add_argument('--force',action='store_true',help='Refresh again even if already completed')
    args=ap.parse_args()
    m=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if m.get('completed') and not args.force:
        print('R05 FULL HANDOFF COMPLETED (previously refreshed).');return
    import numpy as np
    import pandas as pd
    import torch, transformers, matplotlib, networkx, sklearn, jieba, streamlit, plotly
    from model_train.bert.bert_infer import EmotionPredictor
    MODEL_DIR = ROOT / "model_train/bert/save_model/roberta_R05"
    from model_train.common import compute_metrics
    if sha(MODEL_DIR/'model.safetensors')!=m['weights_sha256']:raise RuntimeError('R05 weights SHA-256 mismatch')
    cfg=json.loads((MODEL_DIR/'inference_config.json').read_text(encoding='utf-8-sig'))
    for split in ['train','val']:
        assert sha(ROOT/f'data/clean/smp_{split}.csv')==cfg[f'{split}_sha256']
    assert sha(ROOT/'data/clean/smp_test.csv')==m['test_sha256']
    test=pd.read_csv(ROOT/'data/clean/smp_test.csv',dtype=str,keep_default_na=False)
    weibo=pd.read_csv(ROOT/'data/clean/weibocov_monitor_input.csv',dtype=str,keep_default_na=False)
    assert len(test)==8000 and test.domain.value_counts().to_dict()=={'usual':5000,'virus':3000}
    assert len(weibo)==12000 and weibo._id.is_unique and weibo.content.str.strip().ne('').all()
    assignment=pd.read_csv(ROOT/'opinion_monitor/topic/doc_topic_dist.csv',dtype={'_id':str})
    assert assignment._id.is_unique and set(assignment._id)==set(weibo._id)
    m['completed']=False;m['status']='refresh_in_progress';dump(MANIFEST,m)
    predictor=EmotionPredictor(model_dir=MODEL_DIR)
    assert predictor.max_length==256 and sum(p.numel() for p in predictor.model.parameters())==102272262
    print('R05 device:',predictor.device,flush=True)
    def infer(texts,tag):
        rows=[]
        for i in range(0,len(texts),256):
            rows.extend(predictor.predict_batch(texts[i:i+256],batch_size=16))
            print(f'{tag}: {len(rows)}/{len(texts)}',flush=True)
        probs=np.array([[r['p_'+l] for l in LABELS] for r in rows])
        assert len(rows)==len(texts) and np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1,atol=1e-5)
        assert [LABELS[i] for i in probs.argmax(axis=1)]==[r['pred_label'] for r in rows]
        return rows
    # A genuine full test run; the original GPU results are comparison references, not new outputs.
    started=time.perf_counter();rows=infer(test.content.tolist(),'R05 test');elapsed=time.perf_counter()-started
    frame=test[['id','domain','content','label']].rename(columns={'label':'true_label'}).copy()
    frame['pred_label']=[r['pred_label'] for r in rows];frame['confidence']=[r['score'] for r in rows]
    for l in LABELS:frame['prob_'+l]=[r['p_'+l] for r in rows]
    agreement=None
    if args.reference:
        saved=pd.read_csv(args.reference,dtype={'id':str},keep_default_na=False)
        for c in ['id','domain','content','true_label']:assert frame[c].astype(str).equals(saved[c].astype(str)),c
        agreement=float(np.mean(frame.pred_label.to_numpy()==saved.pred_label.to_numpy()))
        print('Original prediction agreement:',agreement)
        if agreement!=1:print('NOTICE: runtime numerical differences; new results are reported separately.')
    results=ROOT/'model_train/out/member_results';results.mkdir(parents=True,exist_ok=True)
    metrics={};confusion=None
    for scope in ['overall','usual','virus']:
        part=frame if scope=='overall' else frame[frame.domain==scope]
        v=compute_metrics(part.true_label,part.pred_label);cm=v.pop('confusion_matrix');metrics[scope]=v
        if scope=='overall':confusion=cm
    mean=(metrics['usual']['macro_f1']+metrics['virus']['macro_f1'])/2
    measured={'accuracy':metrics['overall']['accuracy'],'overall_macro_f1':metrics['overall']['macro_f1'],'usual_macro_f1':metrics['usual']['macro_f1'],'virus_macro_f1':metrics['virus']['macro_f1'],'mean_domain_macro_f1':mean}
    deltas={k:measured[k]-m['original_fp16_test_metrics_reference'][k] for k in measured}
    print('New test metrics:',measured,flush=True);print('Delta vs original FP16 run:',deltas,flush=True)
    frame.to_csv(results/'pred_R05_test.csv',index=False,encoding='utf-8-sig')
    dump(results/'eval_bert.json',{'model':'roberta_R05','prediction_csv':'model_train/out/member_results/pred_R05_test.csv','test_metrics':metrics,'confusion_matrix':confusion.tolist(),'mean_domain_macro_f1':mean,'weights_sha256':m['weights_sha256'],'original_metrics_delta':deltas})
    pd.DataFrame(confusion,index=LABELS,columns=LABELS).to_csv(results/'confusion_bert.csv',encoding='utf-8-sig')
    d=pd.read_csv(results/'eval_metrics.csv');d=d[d.model=='textcnn']
    d=pd.concat([d,pd.DataFrame([{'model':'roberta_R05','scope':k,**{f:v for f,v in a.items() if f!='per_class'}} for k,a in metrics.items()])],ignore_index=True)
    d.to_csv(results/'eval_metrics.csv',index=False,encoding='utf-8-sig')
    c=pd.read_csv(results/'experiment_compare.csv');c=c[c.model=='textcnn']
    c=pd.concat([c,pd.DataFrame([{'model':'roberta_R05','params':102272262,'train_time_sec':np.nan,'infer_ms_per_sample':np.nan,'throughput_per_sec':np.nan,'test_accuracy':measured['accuracy'],'test_macro_f1':measured['overall_macro_f1'],'usual_macro_f1':measured['usual_macro_f1'],'virus_macro_f1':measured['virus_macro_f1'],'device':str(predictor.device)+'; timing not comparable'}])],ignore_index=True)
    c.to_csv(results/'experiment_compare.csv',index=False,encoding='utf-8-sig')
    dump(results/'R05_inference_metadata.json',{'device':str(predictor.device),'torch':torch.__version__,'transformers':transformers.__version__,'test_end_to_end_seconds':elapsed,'test_records':8000,'prediction_agreement':agreement,'batch_size':16,'weights_sha256':m['weights_sha256'],'original_fp16_metrics_delta':deltas})
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4));table=d.pivot(index='scope',columns='model',values='macro_f1').reindex(['overall','usual','virus'])
    table.plot.bar(ax=ax,color=['#D98DAA' if x=='roberta_R05' else '#6E97C8' for x in table.columns],rot=0);ax.set_ylim(0,1);ax.set_ylabel('Macro-F1');ax.legend(frameon=False);fig.tight_layout();fig.savefig(results/'model_compare_f1.png',dpi=200);plt.close(fig)
    rows=infer(weibo.content.tolist(),'R05 Weibo-COV')
    for f in ['pred_label','score']+['p_'+l for l in LABELS]:weibo[f]=[r[f] for r in rows]
    out=ROOT/'model_train/out/weibocov_pred.csv';tmp=out.with_suffix('.tmp');weibo.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(out)
    from model_train.model_infer_api import batch_predict_dataframe,_PREDICTORS
    from model_train.bert.predict_bert import BertPredictor
    adapter=BertPredictor.__new__(BertPredictor);adapter.inner=predictor;_PREDICTORS['bert']=adapter
    sample=batch_predict_dataframe(weibo.head(2)[['content']],model_name='bert',batch_size=2)
    assert len(sample)==2 and set(['pred_label','confidence']+['prob_'+l for l in LABELS])<=set(sample.columns)
    print('Legacy inference API: PASSED',flush=True)
    env=dict(os.environ,MPLBACKEND='Agg',PYTHONUTF8='1')
    for script in ['preprocess/verify_delivery.py','opinion_monitor/topic/refresh_emotions.py','opinion_monitor/topic/review.py','opinion_monitor/topic/figures.py','opinion_monitor/topic/report.py','opinion_monitor/timeline/run_timeline.py']:
        print('RUN:',script,flush=True);subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,env=env,check=True)
    shutil.copy2(ROOT/'opinion_monitor/analysis_zh.md',ROOT/'opinion_monitor/topic/analysis_zh.md')
    assert int(pd.read_csv(ROOT/'opinion_monitor/timeline/weekly_stats.csv').n_posts.sum())==12000
    assert int(pd.read_csv(ROOT/'opinion_monitor/timeline/stages.csv').n_posts.sum())==12000
    m.update(completed=True,status='refreshed',device=str(predictor.device),test_metrics=measured,test_metrics_delta=deltas,test_prediction_agreement=agreement,weibo_prediction_sha256=sha(out),topic_emotions_and_timeline_recomputed=True)
    dump(MANIFEST,m)
    print('R05 FULL HANDOFF COMPLETED',flush=True)
if __name__=='__main__':main()
