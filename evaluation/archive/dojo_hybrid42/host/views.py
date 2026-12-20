"""Read-only coverage-restricted index of original V3.7 training examples."""
from pathlib import Path
import json,os,hashlib
import cv2,numpy as np
def describe(im):
 im=im[120:353,54:586]
 z=cv2.resize(im,(52,25),interpolation=cv2.INTER_AREA).astype('f')
 z-=np.median(z,axis=1,keepdims=True)
 return np.clip(z,-115,115).reshape(-1)
def nearest(root,t,im,count=3):
 key='classify_objects' if t=='classify_objects_by_language' else t
 with np.load(root/(key+'.npz'),allow_pickle=False)as db:
    dx=db['vectors']-describe(im)
    order=np.argsort(np.mean(abs(dx),axis=1),kind='stable')
    return db['uids'][order[:count]].tolist()
def getview(root,uid):
 h=json.loads((root/'manifest.json').read_bytes())['evidence'][uid]
 files=[(root/(uid+e)).read_bytes() for e in ('.json','.jpg')]
 assert [hashlib.sha256(f).hexdigest()for f in files]==h
 return json.loads(files[0]),files[1]
