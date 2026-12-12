# -*- coding: utf-8 -*-
"""Import the exact previously supplied model weights from best_model.zip."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, zipfile
ROOT=Path(__file__).resolve().parent
TARGET=ROOT/'model_train/bert/save_model/roberta_R05/model.safetensors'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path,nargs='?',default=Path.home()/'Downloads/best_model.zip')
    args=parser.parse_args()
    expected=json.loads((ROOT/'R05_delivery_manifest.json').read_text(encoding='utf-8'))['weights_sha256']
    if TARGET.exists() and sha(TARGET)==expected:
        print('R05 weights already installed and verified.');return
    with zipfile.ZipFile(args.archive) as z:
        member='best_model/model.safetensors'
        if member not in z.namelist():raise ValueError('Expected original best_model.zip with '+member)
        tmp=TARGET.with_suffix('.tmp')
        try:
            with z.open(member) as r,tmp.open('wb') as w:shutil.copyfileobj(r,w)
            if sha(tmp)!=expected:raise ValueError('Wrong model weights: SHA-256 mismatch')
            tmp.replace(TARGET)
        finally:
            if tmp.exists():tmp.unlink()
    print('R05 weights installed and verified:',TARGET)
if __name__=='__main__':main()
