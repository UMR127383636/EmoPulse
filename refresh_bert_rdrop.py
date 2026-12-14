"""Recompute the existing EmoPulse dashboard using BERT R-Drop (seed 42).
Original R05 and TextCNN files are read-only. No training or LDA refit.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
MODEL = 'bert_rdrop10_s42'
MODEL_DIR = ROOT / 'model_train/bert/save_model' / MODEL
EXPECTED_SHA = 'ef77a104b84e606ca60e207b038b35abcd96735282847cb71577e5859bf8661c'
LABELS = ['angry', 'fear', 'happy', 'neutral', 'sad', 'surprise']
TARGET = ROOT / (MODEL + '_results')
TEST = ROOT / 'model_train/out/member_results/pred_R05_test.csv'
WEIBO = ROOT / 'model_train/out/weibocov_pred.csv'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def build(predictor, stage, batch_size):
    import numpy as np
    import pandas as pd
    from model_train.common import compute_metrics

    test = pd.read_csv(TEST, dtype=str, keep_default_na=False)
    weibo = pd.read_csv(WEIBO, dtype=str, keep_default_na=False)
    assert len(test) == 8000 and test.domain.value_counts().to_dict() == {'usual': 5000, 'virus': 3000}
    assert not test.duplicated(['domain', 'id']).any() and test.true_label.isin(LABELS).all()
    assert len(weibo) == 12000 and weibo._id.is_unique
    assert test.content.str.strip().ne('').all() and weibo.content.str.strip().ne('').all()
    assignments = pd.read_csv(ROOT/'opinion_monitor/topic/doc_topic_dist.csv', dtype={'_id': str})
    assert assignments._id.is_unique and set(assignments._id) == set(weibo._id)

    def infer(texts, tag):
        rows = []
        started = time.perf_counter()
        for i in range(0, len(texts), 256):
            rows.extend(predictor.predict_batch(texts[i:i+256], batch_size=batch_size))
            print(f'{tag}: {len(rows)}/{len(texts)}', flush=True)
        probs = np.array([[r['p_'+label] for label in LABELS] for r in rows])
        assert len(rows) == len(texts) and [r['text'] for r in rows] == texts
        assert np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(axis=1), 1, atol=1e-5)
        assert [LABELS[i] for i in probs.argmax(axis=1)] == [r['pred_label'] for r in rows]
        assert np.allclose(probs.max(axis=1), [r['score'] for r in rows], atol=1e-6)
        return rows, time.perf_counter() - started

    out = stage/'model_train/out/member_results'
    out.mkdir(parents=True)
    rows, test_time = infer(test.content.tolist(), 'BERT test')
    pred = test[['id','domain','content','true_label']].copy()
    pred['pred_label'] = [r['pred_label'] for r in rows]
    pred['confidence'] = [r['score'] for r in rows]
    for l in LABELS:
        pred['prob_'+l] = [r['p_'+l] for r in rows]
    pred_path = out/'pred_bert_rdrop10_s42_test.csv'
    pred.to_csv(pred_path, index=False, encoding='utf-8-sig')
    metrics, matrices = {}, {}
    for scope in ('overall','usual','virus'):
        part = pred if scope == 'overall' else pred[pred.domain == scope]
        result = compute_metrics(part.true_label, part.pred_label)
        matrices[scope] = result.pop('confusion_matrix')
        metrics[scope] = result
        assert result['n'] == len(part)
    mean_f1 = (metrics['usual']['macro_f1'] + metrics['virus']['macro_f1']) / 2
    dump(out/'eval_bert.json', {'model': MODEL, 'weights_sha256': EXPECTED_SHA,
        'prediction_csv': (Path(TARGET.name)/pred_path.relative_to(stage)).as_posix(),
        'test_metrics': metrics, 'confusion_matrix': matrices['overall'].tolist(),
        'mean_domain_macro_f1': mean_f1, 'test_end_to_end_seconds': test_time})
    for scope, matrix in matrices.items():
        pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_csv(out/f'confusion_bert_{scope}.csv', encoding='utf-8-sig')
    print('New BERT overall accuracy:',metrics['overall']['accuracy'],flush=True)
    print('New BERT overall Macro-F1:',metrics['overall']['macro_f1'],flush=True)
    print('New BERT Mean F1:',mean_f1,flush=True)

    # Only original text and metadata are reused; all prediction fields are regenerated.
    rows, weibo_time = infer(weibo.content.tolist(), 'BERT Weibo-COV')
    for field in ['pred_label','score']+['p_'+l for l in LABELS]:
        weibo[field] = [r[field] for r in rows]
    weibo_path = stage/'model_train/out/weibocov_pred.csv'
    weibo.to_csv(weibo_path, index=False, encoding='utf-8-sig')

    # Run existing topic/timeline code inside a disposable directory. The old outputs
    # and LDA assignments in the main repository are never overwritten.
    shutil.copytree(ROOT/'opinion_monitor/topic', stage/'opinion_monitor/topic', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'opinion_monitor/timeline', stage/'opinion_monitor/timeline', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'opinion_monitor/figures', stage/'opinion_monitor/figures')
    shutil.copytree(ROOT/'data/dict', stage/'data/dict')
    topic = stage/'opinion_monitor/topic'
    for filename in ('refresh_emotions.py','report.py','figures.py'):
        path = topic/filename
        s = path.read_text(encoding='utf-8-sig').replace('RoBERTa R05','BERT R-Drop (seed 42)').replace('Updated topic emotions using R05','Updated topic emotions using BERT R-Drop').replace('refresh_r05.py','refresh_bert_rdrop.py')
        path.write_text(s,encoding='utf-8')
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1')
    for rel in ('opinion_monitor/topic/refresh_emotions.py','opinion_monitor/topic/review.py',
                'opinion_monitor/topic/figures.py','opinion_monitor/topic/report.py',
                'opinion_monitor/timeline/run_timeline.py'):
        print('RUN:',rel,flush=True)
        subprocess.run([sys.executable,str(stage/rel)],cwd=stage,env=env,check=True)
    shutil.copy2(stage/'opinion_monitor/analysis_zh.md',topic/'analysis_zh.md')
    for name in ('weekly_stats','stages'):
        assert int(pd.read_csv(stage/f'opinion_monitor/timeline/{name}.csv').n_posts.sum()) == 12000
    assert int(pd.read_csv(topic/'topic_emotion_table.csv').n_posts.sum()) == int((assignments.topic_id>=0).sum())
    # Keep only result files, not duplicate scripts or dictionary sources.
    for folder in (topic,stage/'opinion_monitor/timeline'):
        for p in folder.glob('*.py'): p.unlink()
        for p in folder.glob('__pycache__'): shutil.rmtree(p)
    if (topic/'README.md').exists(): (topic/'README.md').unlink()
    shutil.rmtree(stage/'data')
    dump(stage/'manifest.json', {'completed': True,'model': MODEL,'weights_sha256': EXPECTED_SHA,
        'test_records': len(test),'weibo_records': len(weibo),'test_source_sha256': sha(TEST),
        'weibo_source_sha256': sha(WEIBO),'weibo_prediction_sha256': sha(weibo_path),
        'test_prediction_sha256': sha(pred_path),'device': str(predictor.device),
        'max_length': predictor.max_length,'batch_size': batch_size,'test_seconds': test_time,
        'weibo_seconds': weibo_time,'topic_assignment_reused': True,
        'topic_emotions_and_timeline_recomputed': True})


def main():
    raise SystemExit("Historical refresh disabled. Use rebuild_timeline_bert.py or explicit BERT CLI for new text.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', choices=['cuda','cpu'], default=None)
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()
    if not 1 <= args.batch_size <= 16: ap.error('batch size must be 1..16')
    if TARGET.exists(): ap.error('Results already exist; move the results directory aside before rerunning.')
    weights = MODEL_DIR/'model.safetensors'
    if not weights.is_file() or weights.stat().st_size != 409112544 or sha(weights) != EXPECTED_SHA:
        ap.error('BERT weight verification failed. Run git lfs pull in the original clone.')
    from model_train.bert.bert_infer import EmotionPredictor
    predictor = EmotionPredictor(model_dir=MODEL_DIR, device=args.device)
    assert predictor.max_length == 128
    print('Verified BERT model:', MODEL, 'device:', predictor.device, flush=True)
    # Build in a temporary sibling and publish only after every validation succeeds.
    with tempfile.TemporaryDirectory(prefix='bert_refresh_') as tmp:
        stage = Path(tmp)/TARGET.name
        build(predictor, stage, args.batch_size)
        if TARGET.exists(): raise RuntimeError('Target already exists; refusing to overwrite.')
        # temp may be on a different Windows volume: copy to a local temporary directory then rename.
        with tempfile.TemporaryDirectory(prefix='.bert_publish_',dir=ROOT) as publish:
            dest = Path(publish)/TARGET.name
            shutil.copytree(stage,dest)
            dest.rename(TARGET)
    print('BERT FULL DASHBOARD REFRESH COMPLETED',flush=True)
    print('Restart Streamlit to use:',TARGET,flush=True)

if __name__ == '__main__':
    main()
