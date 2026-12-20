"""Fresh SAM2 masks prompted by a measured instance in each visible frame."""
from .events import *
from .physics import project
import cv2,sys,os
from tracking import Segmenter
from common import decode,save
from measure import color,compatible
import torch
cv2.setNumThreads(1)
def prompt(task,name,pt):
 # Half-sizes in the 640x480 camera. Some simulated origins are at the base.
 w,h,y={
 'cover_blocks':(34,36,0),'fill_pen_holder':(31,36,7),'insert_tubes':(16,31,9),
 'deposit_coin':(15,16,0),'play_tic_tac_toe':(19,18,0),'stack_bowls':(49,42,0),
 'make_toast':(34,47,0),'pour_balls_into_vase':(45,49,0),'pour_liquid_into_cup':(40,57,0),
 'hang_mugs':(65,48,0),'push_T':(61,57,0),'swap_T':(50,45,0),'fasten_screws':(15,15,0),
 'put_bottles_into_dustbin':(32,55,0),'insert_key':(27,20,0),'build_tower':(50,32,0)
 }.get(task,(21,21,0))
 if name=='keyboard':w,h=85,48
 x0,y0=pt
 return np.clip([x0-w,y0+y-h,x0+w,y0+y+h],0,[640,480,640,480])
def select(img,uv,logits,scores,box,crop,task):
 x,y,X,Y=box.astype(int);area=(X-x)*(Y-y);best=-1;res=None
 if area<=0:return
 r,c=crop
 patch=img[r:r+224,c:c+224]
 b,g,red=cv2.split(patch.astype('i'))
 visible=np.maximum(np.maximum(red,g),b)>=42
 # Exclude the furniture and gripper from light props. Marker hue is known from transfer.py.
 if task in ('build_tower','stack_bowls','plug_in_charger','insert_key'):visible&=(b+10>=red)&(g>90)
 if task=='fill_pen_holder':visible&=(b>g+20)&(b>red+10)
 if task=='arrange_largest_number':visible&=(np.maximum(red,b)-g>32)|(g>red+30)
 for logit,score in zip(logits,scores):
  if score<C['min_mask_score']:continue
  raw=((cv2.resize(logit,(224,224))>0)&visible).astype('uint8')
  n,lab,stat,_=cv2.connectedComponentsWithStats(raw,8)
  if n<2:continue
  j=1+stat[1:,4].argmax();size=int(stat[j,4])
  if size<C['min_area'] or size<raw.sum()*C['component_fraction']:continue
  yy,xx=np.where(lab==j);xx+=c;yy+=r
  purity=((xx>=x)&(xx<X)&(yy>=y)&(yy<Y)).mean()
  if purity<.8 or size>area*.93:continue
  cx,cy=uv
  if np.hypot(xx.mean()-cx,yy.mean()-cy)>.35*max(X-x,Y-y):continue
  dist=norm(np.stack([xx,yy],1)-uv)
  if dist.min()>min(6,.15*min(X-x,Y-y)):continue
  if dist.mean()>.55*max(X-x,Y-y):continue
  value=score+purity*.1-dist.min()*.02-dist.mean()/max(X-x,Y-y)*.3
  if value>best:
   best=value
   res=(np.stack([xx,yy]).astype(np.int16),float(score))
 return res

@torch.inference_mode()
def segment(model,f,task,seq,z):
 jobs=[];base={}
 obs=observed(f)
 offset={'fill_pen_holder':.041,'plug_in_charger':.035,'insert_tubes':.088,'stack_bowls':.032}
 for s in seq:
  if s['kind']!='OBJECT':continue
  a,b=s['lo'],s['hi'];uv=project(z,obs[s['instance']]+[0,0,offset.get(task,0)]);ef=s['reference']
  pair=seq[s['pair']-1] if s['pair'] else None
  frames=[]
  if pair:frames.append(pair['lo'])
  if s['source']=='grasp_center':
   frames.extend([max(1,min(a,s['close']-k)) for k in [16,8,2]])
   frames.extend([a-10,a-5])
   if task=="fill_pen_holder":frames.extend([a-23,a-19])
  frames.append(a)
  base[ef]=[i for i in dict.fromkeys(frames) if 0<i<=a]
  for t in dict.fromkeys(base[ef]+list(range(a,b+1))):
   pt=uv[t]
   if t>=a and s['source']=='grasp_center' and not z[s['arm']+'_projection_valid'][t]:continue
   if np.isfinite(pt).all() and (pt>=0).all() and (pt<[640,480]).all():
    jobs.append((ef,t,pt,prompt(task,s['instance'],pt)))
 masks={};app={};score={}
 for k in range(0,len(jobs),12):
  block=jobs[k:k+12]
  rgb=[decode(f['vision/cam_head/colors'][t]) for _,t,_,_ in block]
  crops=[tuple(np.clip(np.rint(j[2][::-1]).astype(int)-112,0,[256,416])) for j in block]
  im=torch.as_tensor(np.stack([img[r:r+224,c:c+224] for img,(r,c) in zip(rgb,crops)])[:,:,:,::-1].copy(),device='cuda').permute(0,3,1,2).float()/255
  im=torch.nn.functional.interpolate(im,(1024,1024),mode='bilinear',align_corners=False)
  origins=np.array(crops)[:,::-1]
  b=(np.array([j[3] for j in block])-np.tile(origins,(1,2)))*(1024/224)
  pts=(np.array([j[2] for j in block])-origins)*(1024/224)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   out=model.model(pixel_values=(im-model.mean)/model.std,input_points=torch.tensor(pts[:,None,None],device='cuda',dtype=torch.float32),input_boxes=torch.tensor(b[:,None],device='cuda',dtype=torch.float32),multimask_output=True)
  for (ef,t,pt,box),img,crop,logits,scores in zip(block,rgb,crops,out.pred_masks[:,0].float().cpu().numpy(),out.iou_scores[:,0].float().cpu().numpy()):
   item=select(img,pt,logits,scores,box,crop,task)
   if item is None:continue
   m,conf=item; masks[ef,t]=m;app[ef,t]=color(img,m);score[ef,t]=conf
 keep={}
 for s in seq:
  if s['kind']!='OBJECT':continue
  ef=s['reference'];a,b=s['lo'],s['hi']
  pair=seq[s['pair']-1] if s['pair'] else None
  hits=[i for i in base[ef] if (ef,i) in masks]
  # At the original issue use only that frame. A failed pairing can still
  # use a pregrasp view for a separately issued transport, never the reverse.
  if hits:
   t=hits[0]
   if pair and t==pair['lo']:
    pair.update(hi=a,next_id=s['id'])
   s.update(reference_frame=t,ref_start=t,mask_score=score[ef,t])
   keep[ef+'_'+str(t)]=masks[ef,t]
   for i in range(a,b+1):
    if (ef,i) not in masks:continue
    m=masks[ef,i];size=masks[ef,t].shape[1]
    if .12*size<=m.shape[1]<=2.5*size and compatible(app[ef,t],app[ef,i]):
     keep[ef+'_'+str(i)]=m
  if s['source']=='verified_track' and not hits:
   s.update(kind='EEF',source='actual_tcp',role='free_motion',reference='',fallback='slide_without_mask')
 return keep

def run(row,model):
 uid=row['episode_uid'];folder=D/'annotations';target=folder/(uid+'.json')
 if target.exists() and json.loads(target.read_text()).get('revision')==3:return
 seq,z=movements(row)
 with h5py.File(row['episode_path']) as f:
  masks=segment(model,f,row['task_name'],seq,z)
 path=folder/(uid+'.npz');tmp=path.with_suffix('.tmp.npz')
 np.savez_compressed(tmp,**z,**masks);tmp.replace(path)
 save(target,dict(episode_uid=uid,segments=seq,sam_crop=224,revision=3))
if __name__=='__main__':
 rank,world,limit=map(int,sys.argv[1:])
 model=Segmenter('cuda')
 print('loaded',rank,flush=True)
 for j,r in enumerate(episodes()[:limit][rank::world]):
  run(r,model)
  if j%20==0:print(j,r['episode_uid'],flush=True)
