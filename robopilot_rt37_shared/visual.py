"""RoboTwin RGB only. Localize at a precontact view, verify independently during transport."""
import numpy as np,cv2,torch
from dynamic import runs,motion,cfg,norm,arms
from grasp37 import C,direction
from tracking import Segmenter,flow,pick
from measure import color,compatible
from .jaw import envelope,veto

def proposals(z,raw,stats):
 out=[]
 for arm,(xy,p,g,pv) in raw.items():
  uv=z[arm+'_uv']
  for close,last in runs(g<cfg['grip_band']):
   if not close or last-close<4:continue
   stats['closures']+=1
   mid=np.median(g[close:last+1])
   for q,r in runs(g[close:last+1]<=mid+.10):
    start=close+q;stop=close+r
    ids=np.flatnonzero(motion(p[start:stop+1]))+start
    if len(ids)<C['min_steps']:continue
    l,h=int(ids[0]),int(ids[-1])+1
    if not z[arm+'_projection_valid'][l:h+1].all() or norm(np.diff(p[l:h+1],axis=0)).max()>cfg['jump_m']:continue
    if norm(np.ptp(uv[l:h+1],axis=0))*2<C['min_motion_px']:continue
    other='left' if arm=='right' else 'right'
    shared=(raw[other][2][l:h+1]<cfg['grip_band'])&(norm(p[l:h+1]-raw[other][1][l:h+1])<.12)
    if shared.any():stats['shared']+=1;continue
    # Include the beginning of the contiguous approach, if present.
    mv=motion(p[:close+1]);moving=np.flatnonzero(mv)
    base=[]
    if len(moving):
     end=int(moving[-1])+1
     start=max([j+1 for i,j in runs(~mv[:end]) if j-i+1>=cfg['rest']]+[0])
     if close-start<=C['lookback'] and start<close:base.append(start)
    base+= [max(0,close-k) for k in (24,12,8)]
    base=[t for t in dict.fromkeys(base) if g[t]>=cfg['grip_band']]
    if not base:continue
    out.append(dict(arm=arm,lo=l,hi=h,close=close,last=last,base=base))
 return out

def strip(m,excluded,point):
 # Reject dark robot components before choosing or propagating a foreground.
 total=int(m.sum())
 if total<C['min_area']:return
 local=m.copy()
 local[excluded]=0
 if local.sum()<.30*total:return
 n,lab,stats,_=cv2.connectedComponentsWithStats(local,8)
 if n<2:return
 keep=1+int(stats[1:,cv2.CC_STAT_AREA].argmax())
 if stats[keep,cv2.CC_STAT_AREA]<C['min_area']:return
 local=(lab==keep).astype('uint8')
 cloud=np.stack(np.nonzero(local)[::-1])
 if norm(cloud.T-point).min()>C['contact_px']/2:return
 return local

def select(img,logits,scores,point,sig,excluded):
 # The local box is a search area, never a foreground target.
 best=-10;hit=None
 for logit,score in zip(logits,scores):
  if score<C['min_mask_score']:continue
  m=(cv2.resize(logit,(320,240))>0).astype('uint8')
  m=strip(m,excluded,point)
  if m is None:continue
  box=cv2.boundingRect(m);x,y,w,h=box
  size=int(m.sum())
  if size<C['min_area'] or size>8800 or w>165 or h>135:continue
  cloud=np.stack(np.nonzero(m)[::-1])
  d=norm(cloud.T-point)
  if d.min()>C['contact_px']/2 or d.mean()>42:continue
  app=color(img,cloud)
  if app[1]<45:continue
  if sig is not None and not compatible(app,sig):continue
  val=score-.006*d.mean()-.011*d.min()
  if val>best:hit=(m,float(score),app);best=val
 return hit

@torch.inference_mode()
def annotate(model,raw,z,frames,stats,jaws):
 proposed=proposals(z,raw,stats)
 if not proposed:return []
 rgb={};gray={};excluded={};jobs=[]
 for s in proposed:
  l,h=s['lo'],s['hi'];uv=z[s['arm']+'_uv']
  rgb.update({j:None for j in list(range(l,h+1))+s['base']})
  s['ref']={};s['key']={};s['sig']=None
  for t in s['base']+sorted(set(range(l,h+1,8))|{h}):
   point=uv[s['close'] if t<l else t]
   if not ((point>=0)&(point<[320,240])).all():continue
   jobs.append((s,t,point))
 for t in rgb:
  rgb[t]=cv2.imdecode(np.frombuffer(frames[t],np.uint8),1)
  gray[t]=cv2.cvtColor(rgb[t],cv2.COLOR_RGB2GRAY)
  excluded[t]=veto(rgb[t],envelope(jaws,t))
 for k in range(0,len(jobs),12):
  block=jobs[k:k+12]
  im=torch.as_tensor(np.stack([rgb[t] for _,t,_ in block]),device=model.device).permute(0,3,1,2).float()/255
  im=torch.nn.functional.interpolate(im,(1024,1024),mode='bilinear',align_corners=False)
  boxes=np.stack([np.r_[pt-22,pt+22] for _,t,pt in block])
  b=torch.tensor(boxes.clip(0,[320,240,320,240])*[3.2,1024/240,3.2,1024/240],device=model.device,dtype=torch.float32)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   res=model.model(pixel_values=(im-model.mean)/model.std,input_boxes=b[:,None],multimask_output=True)
  for (s,t,pt),logits,scores in zip(block,res.pred_masks[:,0].float().cpu().numpy(),res.iou_scores[:,0].float().cpu().numpy()):
   obj=select(rgb[t],logits,scores,pt,s['sig'],excluded[t])
   if obj is None:continue
   if t<s['lo']:
    s['ref'][t]=obj[0];s['sig']=obj[2] if s['sig'] is None else s['sig']
   elif s['sig'] is not None:s['key'][t]=obj[0]
 good=[]
 for s in proposed:
  if not s['ref']:stats['no_reference']+=1;continue
  if len(s['key'])<2:stats['insufficient_masks']+=1;continue
  l,h=s['lo'],s['hi'];uv=z[s['arm']+'_uv'];pts=None
  masks=dict(s['ref']);near=[];deltas=[];steps=[]
  for t in range(l,h+1):
   key=s['key'].get(t)
   if key is not None:m=key;pts=pick(m)
   if pts is None:continue
   m=strip(m,excluded[t],uv[t])
   if m is None:pts=None;continue
   coords=np.rint(pts).astype(int).clip([0,0],[319,239])
   pts=pts[m[coords[:,1],coords[:,0]]>0]
   if len(pts)<C['min_points']:pts=pick(m)
   cloud=np.stack(np.nonzero(m)[::-1])
   if cloud.shape[1]<C['min_area'] or norm(cloud.T-uv[t]).min()>C['contact_px']/2 or not compatible(color(rgb[t],cloud),s['sig']):
    pts=None;continue
   near.append(t);masks[t]=m
   if t>=h:break
   new,ok=flow(gray[t],gray[t+1],pts)
   if ok.sum()<C['min_points']:pts=None;continue
   d=np.median((new-pts)[ok],axis=0)
   pts=new[ok]
   deltas.append(d);steps.append(t)
   m=cv2.warpAffine(m,np.float32([[1,0,d[0]],[0,1,d[1]]]),(320,240),flags=cv2.INTER_NEAREST)
  third=max(1,(h-l+1)//3)
  if len(steps)<C['min_steps'] or not near or near[0]>l+third or near[-1]<h-third:
   stats['short_support']+=1;continue
  ok=np.array([t+1 in masks for t in steps])
  d=2*np.stack(deltas)[ok];w=2*np.diff(uv,axis=0)[np.array(steps)[ok]]
  move,agree=direction(d,w)
  if agree.sum()<C['min_steps'] or agree.sum()<C['min_agreement']*move.sum() or norm(np.ptp(np.cumsum(np.vstack(([0.,0.],d[agree])),axis=0),axis=0))<C['min_motion_px']:
   stats['weak_motion']+=1;continue
  s.update(masks=masks,matched_steps=int(agree.sum()),agreement=float(agree.sum()/move.sum()),contact_frames=len(near))
  good.append(s)
 return good
