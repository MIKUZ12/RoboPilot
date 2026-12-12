"""SAM2 box prompts on keyframes, bidirectional pyramidal LK between prompts."""
from geometry import *
from scipy.ndimage import gaussian_filter1d
def candidates(j):
 idx=np.asarray(j['active_subtask_index'])
 byid={o['object_id']:o for o in j.get('objects',[])}
 out=[]
 for s in sorted(j['subtasks'],key=lambda s:s['start_frame']):
  l,r=s['start_frame'],s['end_frame'];oid=s.get('object_id')
  if oid in byid:
   o=byid[oid];box=np.array(o['resolved_bbox']);ok=np.array(o['resolved_bbox_valid'],bool)
  else:
   box=np.array(j['active_object_bbox']);ok=np.array(j['bbox_valid'],bool)&(idx==s['index'])
  # Only merge explicitly identical, overlapping object tracks.
  prev=next((c for c in out if oid and c['oid']==oid and c['r']>=l and oid in byid),None)
  if prev is not None:
   prev['r']=max(r,prev['r']);prev['subs'].append(s);continue
  x,y,X,Y=box.T;h,w=j['image_shape']
  ok&=(x>=0)&(y>=0)&(x<X)&(y<Y)&(X<=w)&(Y<=h)
  out.append(dict(oid=oid or 'local_'+str(s['index']),l=l,r=r,box=box,ok=ok,subs=[s],effect='e'+str(len(out))))
 return out
class Segmenter:
 def __init__(self,device):
  import torch
  from transformers import Sam2Model
  self.device=device
  self.model=Sam2Model.from_pretrained(ROOT.parent/'sam2',local_files_only=True).eval().to(device)
  self.mean=torch.tensor([.485,.456,.406],device=device)[:,None,None]
  self.std=torch.tensor([.229,.224,.225],device=device)[:,None,None]
 def run(self,rgb,cs):
  import torch
  jobs=[]
  for c in cs:
   c['key']={};prev=-100
   for t in range(c['l'],c['r']+1):
    if c['ok'][t] and (t-prev>=rules['sam_interval'] or not c['ok'][t-1] or t==c['r']):
     jobs.append((c,t,c['box'][t]));prev=t
  h,w=rgb[0].shape[:2]
  with torch.inference_mode():
   for k in range(0,len(jobs),12):
    group=jobs[k:k+12]
    im=torch.as_tensor(np.stack([rgb[t] for _,t,_ in group]),device=self.device).permute(0,3,1,2).float()/255
    im=torch.nn.functional.interpolate(im,(1024,1024),mode='bilinear',align_corners=False)
    boxes=np.array([b for _,_,b in group])*[1024/w,1024/h,1024/w,1024/h]
    b=torch.tensor(boxes[:,None],device=self.device,dtype=torch.float32)
    with torch.autocast('cuda',dtype=torch.bfloat16):
     out=self.model(pixel_values=(im-self.mean)/self.std,input_boxes=b,multimask_output=True)
    masks=out.pred_masks[:,0].float().cpu().numpy();scores=out.iou_scores[:,0].float().cpu().numpy()
    for (c,t,box),logits,iou in zip(group,masks,scores):
     x,y,X,Y=box.astype(int);area=(X-x)*(Y-y);best=-1
     for logit,score in zip(logits,iou):
      m=(cv2.resize(logit,(w,h))>0).astype('uint8');inside=m[y:Y,x:X].sum().item()
      purity=inside/max(1,int(m.sum()));fill=inside/area
      if inside<rules['min_mask_area'] or purity<.75 or not rules['min_box_fill']<=fill<=rules['max_box_fill']:continue
      value=float(score)*purity+0.2*fill
      if score>=.55 and value>best:
       best=value;m[:y]=0;m[Y:]=0;m[:,:x]=0;m[:,X:]=0
       c['key'][t]=(m,float(score))
def pick(mask):
 inner=cv2.erode(mask,np.ones((3,3),np.uint8))
 y,x=np.where(inner if inner.sum()>=12 else mask)
 pts=np.stack([x,y],1).astype('float32')
 # spatially dispersed seeds, including low-texture surfaces
 start=np.argmin(((pts-pts.mean(0))**2).sum(1))
 ix=[start];d=np.full(len(pts),np.inf)
 for _ in range(23):
  d=np.minimum(d,((pts-pts[ix[-1]])**2).sum(1))
  if d.max()<4:break
  ix.append(d.argmax())
 return pts[ix]
def flow(old,new,p):
 kw=dict(winSize=(15,15),maxLevel=2,minEigThreshold=1e-5)
 q,ok,err=cv2.calcOpticalFlowPyrLK(old,new,p,None,**kw)
 rev,ok2,_=cv2.calcOpticalFlowPyrLK(new,old,q,None,**kw)
 good=ok[:,0].astype(bool)&(ok2[:,0]>0)&(err[:,0]<30)&(np.linalg.norm(p-rev,axis=1)<rules['fb_px'])
 if good.any():
  v=q-p;med=np.median(v[good],0);good&=np.linalg.norm(v-med,axis=1)<3
 return q,good
def track(c,gray,folder):
 l,r=c['l'],c['r'];n=r-l+1;h,w=gray[0].shape
 xy=np.full((n,24,2),np.nan,'f');vis=np.zeros((n,24),bool);gen=np.full(n,-1,int)
 rep=np.full((n,2),np.nan,'f');conf=np.zeros(n,'f')
 png=[];sizes=[];p=None;ids=None;serial=-1
 for k,t in enumerate(range(l,r+1)):
  key=c['key'].get(t);m=None
  if not c['ok'][t]:p=None
  if p is not None:
   q,good=flow(gray[t-1],gray[t],p)
   x,y,X,Y=np.rint(c['box'][t]).astype(int)
   good&=(q[:,0]>=x)&(q[:,0]<X)&(q[:,1]>=y)&(q[:,1]<Y)
   if key:
    ix,iy=np.clip(np.rint(q).astype(int),0,[w-1,h-1]).T
    good&=key[0][iy,ix]>0
   if good.sum()>=rules['min_points']:
    delta=np.median(q[good]-p[good],0)
    m=cv2.warpAffine(last,np.float32([[1,0,delta[0]],[0,1,delta[1]]]),(w,h),flags=cv2.INTER_NEAREST)
    m[:y]=0;m[Y:]=0;m[:,:x]=0;m[:,X:]=0
    p,ids=q[good],ids[good];rep[k]=rep[k-1]+delta
    conf[k]=min(float(conf[k-1]),float(len(p)/max(1,initial))**.5)
    if m.sum()<rules['min_mask_area'] or not(x<=rep[k,0]<X and y<=rep[k,1]<Y):
     m=None;rep[k]=np.nan;conf[k]=0
   else:p=None
  if key:
   m,conf[k]=key
   center=np.array(np.where(m)[::-1]).mean(axis=1)
   rep[k]=center if not np.isfinite(rep[k]).all() else .65*rep[k]+.35*center
   p=pick(m);ids=np.arange(len(p));serial+=1;initial=len(p)
  if m is None or len(p)<rules['min_points']:
   p=None;rep[k]=np.nan;conf[k]=0;sizes.append(0);continue
  gen[k]=serial;xy[k,ids]=p;vis[k,ids]=True;last=m
  data=cv2.imencode('.png',m*255,[cv2.IMWRITE_PNG_COMPRESSION,3])[1];sizes.append(len(data));png.append(data)
 f=folder/'object_masks'/(c['effect']+'.npz')
 np.savez(f,png=np.concatenate(png) if png else np.empty(0,'u1'),offsets=np.cumsum([0]+sizes))
 valid=conf>0
 return dict(point_tracks=xy,point_visibility=vis,point_generation=gen,representative_track=rep,tracking_confidence=conf,mask_validity=valid,frames=np.arange(l,r+1),object_id=c['oid'],representative_point_definition='SAM mask centroid + robust median inlier displacement, reanchored on confirmed SAM frames',label_source='Steer-S1 boxes / SAM2.1-tiny / FB-LK')
def readmask(path,k):
 with np.load(path) as d:
  a,b=d['offsets'][k:k+2]
  if a==b:return None
  return cv2.imdecode(d['png'][a:b],0)
