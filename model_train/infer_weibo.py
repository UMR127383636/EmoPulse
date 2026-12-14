# -*- coding: utf-8 -*-
"""R05 fresh inference. Refuses to append to previous predictions."""
from pathlib import Path
import argparse, sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model_train.bert.bert_infer import EmotionPredictor, LABELS

def main():
    raise SystemExit("Historical refresh disabled. Use rebuild_timeline_bert.py or explicit BERT CLI for new text.")
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=ROOT/'data/clean/weibocov_monitor_input.csv')
    ap.add_argument('--output',type=Path,default=ROOT/'model_train/out/weibocov_pred.csv')
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--chunk',type=int,default=1000)
    ap.add_argument('--overwrite',action='store_true')
    args=ap.parse_args()
    if args.output.exists() and not args.overwrite: ap.error('Output exists; use a new path or --overwrite for full recomputation')
    if min(args.chunk,args.batch_size)<1: ap.error('Positive sizes required')
    df=pd.read_csv(args.input,dtype=str,keep_default_na=False)
    assert df['_id'].is_unique and df['content'].str.strip().ne('').all()
    fields=['pred_label','score']+[f'p_{l}' for l in LABELS]
    assert not set(fields)&set(df.columns)
    predictor=EmotionPredictor()
    rows=[]
    for i in range(0,len(df),args.chunk):
        rows.extend(predictor.predict_batch(df.content.iloc[i:i+args.chunk].tolist(),args.batch_size))
        print(f'R05: {len(rows)}/{len(df)}',flush=True)
    for key in fields: df[key]=[r[key] for r in rows]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix('.tmp')
    df.to_csv(tmp,index=False,encoding='utf-8-sig')
    tmp.replace(args.output)
    print('Prediction complete:',args.output)
    print('After changing predictions, refresh topic and timeline outputs before launching the app.')
if __name__=='__main__': main()
