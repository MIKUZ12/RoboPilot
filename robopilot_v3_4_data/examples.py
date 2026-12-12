from shared import *
from unified import sidecar,NAMES
from loader import UnifiedDataset,task_reader,NATIVE
import pyarrow.parquet as pq
import torch
V=REP/'visualizations'
special='deposit_coin fasten_screws fold_clothes match_and_pick_from_conveyor play_Xylophone pour_balls_into_vase pour_liquid_into_cup press_by_number'.split()
def label(im,text,x,y,sz=.45,color=(234,242,250)):
 cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,color,1,cv2.LINE_AA)
def show(row,s):
 im=np.array(s['video'][0])[:256].copy()
 assert im.shape==(256,320,3),im.shape
 colors=[(42,240,243),(41,255,106),(99,147,255),(255,159,28),(255,209,63),(255,88,160)]
 for col,h in zip(colors,s['complete_plan'].numpy()):
  alpha=cv2.resize(h[:32],(320,256))[:,:,None]**.7
  im[:]=im*(1-alpha)+np.array(col)*alpha
 out=np.full((342,1310,3),(15,23,37),np.uint8)
 out[40:296,10:330]=im
 label(out,row.episode_uid+'   t='+str(row.t)+'    '+row.mode_pair+'    '+row.quality+'    |    full plan on current head RGB',10,23,.53)
 for j,c in enumerate(colors):label(out,['L 0','L 1','L 2','R 0','R 1','R 2'][j],15+j*52,321,.44,c)
 for z,step in enumerate(cfg['anchors']):
  for j in range(8):
   x=344+z*484+j%4*119;y=63+132*(j//4)
   heat=s['future_gpm_target'][z,j,:32].numpy()
   valid=s['future_gpm_valid'][z,j,:32].any()
   name=arms[j//4][0].upper()+[' 0',' Obj',' Post',' Active'][j%4]
   label(out,'+'+str(step)+' '+name,x,y-7,.42)
   if valid:
    out[y:y+92,x:x+115]=cv2.applyColorMap(cv2.resize(np.uint8(heat*255),(115,92)),cv2.COLORMAP_INFERNO)[:,:,::-1]
    if not heat.any():label(out,'done',x+36,y+52)
   else:
    out[y:y+92,x:x+115]=[33,46,63];label(out,'N/A',x+42,y+52,.44,(158,170,182))
 label(out,'0 = A approach / B full EEF     |     N/A = unsupervised     |     done = valid zero     |     anchors query the issued plan',345,320)
 return out
def main():
 V.mkdir(exist_ok=True)
 d=UnifiedDataset(language_dropout=False);w=d.table.to_pandas()
 m=pq.read_table(MAN/'sampling_metadata.parquet')
 assert len(d)==len(m)
 win=pq.read_table(MAN/'windows.parquet')
 w['mode_pair']=win['left_type'].to_pandas()+win['right_type'].to_pandas()
 w['guided']=w.quality!='Replay'
 w['gap']=m['joint_new_intent_ratio'].to_numpy()
 w['real']=m['real_actions'].to_numpy()
 samples={}
 def take(key,mask):
  ix=np.flatnonzero(mask)
  assert len(ix),key
  samples[key]=int(ix[len(ix)//2])
 for a in 'ABC':
  for b in 'ABC':
   key=a+b
   take(key,(w.mode_pair==key)&((w.guided & (w.real==32)) if key!='CC' else (w.real==32)))
 for task in special:take(task,(w.task_name==task)&w.guided)
 for r in pd.read_parquet(MAN/'interactions.parquet').query("source=='repair'").itertuples():
  hit=next(x for x in load(REP/'repair_results.json') if x['uid']==r.episode_uid and x['effect']==r.effect_id)
  t=next(f-h for f in hit['repaired'] for h in cfg['anchors'] if r.issue<=f-h<=r.post_end)
  take('repair_'+r.task_name,(w.episode_uid==r.episode_uid)&(w.t==t))
 take('tail',(w.real==1)&w.guided)
 take('cross',(w.gap>0)&w.guided&(w.real==32))
 take('severe',(w.gap>.5)&(w.mode_pair!='CC'))
 take('priority',m['priority_candidate'].to_numpy()&w.guided)
 for has in (True,False):
  take('reference_'+str(has),(win['left_reference_present'].to_numpy()==has)&w.guided&(w.mode_pair=='BC'))
 results={};thumbs=[];done=0;switch=0
 for key,i in samples.items():
  r=w.iloc[i];ix=win.slice(i,1).to_pylist()[0];meta=m.slice(i,1).to_pylist()[0]
  uid=r.episode_uid;t=int(r.t);ids=[ix[a+'_plan_id'] for a in arms];sc=sidecar(uid)
  s=d[i];orig,lookup=task_reader(r.task_name);n=orig._build_sample(lookup[uid.split('__')[-1]],t)
  assert len(s['video'])==9 and s['action'].shape==(32,80) and s['proprio'].shape==(1,80)
  for k in NATIVE:
   if torch.is_tensor(n[k]):assert torch.equal(s[k],n[k]),k
   elif isinstance(n[k],list):assert len(s[k])==len(n[k]) and all(np.array_equal(x,y) for x,y in zip(s[k],n[k])),k
   else:assert s[k]==n[k]
  assert set(s)==set(NATIVE)|{'guidance_type','complete_plan','reference_present','path_present','plan_present','reference_entities','future_gpm_target','future_gpm_valid'}
  assert s['complete_plan'].shape==(6,48,40)
  g=s['future_gpm_target'];v=s['future_gpm_valid']
  assert g.shape==v.shape==(2,8,48,40) and not v[:,:,32:].any() and not g[~v].any()
  q=torch.nn.functional.pixel_unshuffle(g,2)
  assert q.shape==(2,32,24,20) and torch.equal(torch.nn.functional.pixel_shuffle(q,2),g)
  for j,h in enumerate(cfg['anchors']):
   assert v[j,:,0,0].tolist()==meta['gpm_valid_'+str(h)],(key,uid,t,h)
  assert s['guidance_type']==tuple(NAMES[ix[a+'_type']] for a in arms)
  for j,(a,pid) in enumerate(zip(arms,ids)):
   assert s['path_present'][j].tolist()==ix[a+'_path_present']
   assert bool(s['reference_present'][j])==ix[a+'_reference_present']==bool(s['reference_entities'][j].any())
   assert s['complete_plan'][j*3:j*3+3].flatten(1).any(1).tolist()==ix[a+'_path_present']
   if not pid:assert not v[:,4*j:4*j+4].any();continue
   x=sc.entries[pid]
   if x['type']=='B':assert not v[:,4*j+1:4*j+3].any()
   assert sc.active(a,t)==pid
   k=min(sc.n-2,x['until']);startids=[sc.active(arm,x['issue']) for arm in arms]
   assert np.array_equal(sc.conditions(startids)['complete_plan'][j*3:j*3+3],s['complete_plan'][j*3:j*3+3].numpy())
   for z,h in enumerate(cfg['anchors']):
    if x['post_end']<t+h<sc.n:
     assert not g[z,4*j:4*j+3].any() and v[z,4*j:4*j+3,0,0].tolist()==x['path_present']
     done+=1
     if sc.active(a,t+h) not in (pid,None):switch+=1
  rgb=show(r,s)
  if len(key)==2:
   tile=rgb[:,:336].copy();tile[:38]=[15,23,37]
   label(tile,key,10,25,.59,(98,220,255))
   label(tile,r.task_name+'  #'+uid[-3:]+'  t='+str(t),50,23,.38)
   thumbs.append(tile)
  assert cv2.imwrite(str(V/(key+'.png')),rgb[:,:,::-1])
  results[key]=dict(index=i,episode_uid=uid,t=t,types=r.mode_pair,quality=r.quality,ids=ids,valid=v[:,:,0,0].tolist())
  if key=='severe':
   d.replay_as_base=True;plain=d[i];d.replay_as_base=False
   assert not plain['future_gpm_valid'].any() and torch.equal(plain['action_mask'],s['action_mask']) and plain['prompt']==n['prompt']
 assert done and switch
 sheet=np.vstack([np.hstack(thumbs[i:i+3]) for i in range(0,9,3)])
 cv2.imwrite(str(V/'overview.png'),sheet[:,:,::-1])
 save(REP/'loader_checks.json',dict(samples=results,completed_anchors=done,crossed_next_plan=switch))
 print('tested',len(results),'completed',done,'cross next',switch)
if __name__=='__main__':main()
