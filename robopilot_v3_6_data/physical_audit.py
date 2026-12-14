from physical_review import *
import json
def report():
 w=pd.read_parquet(PHYSICAL/'manifests/windows.parquet')
 old=pd.read_parquet(M/'windows.parquet')
 assert old[['episode_uid','t']].equals(w[['episode_uid','t']])
 events=pd.read_csv(D/'grasp_events.csv');ev=events[events.status=='accepted']
 frame=pd.DataFrame(index=w.index)
 def obj(z):return (z.left_entity=='OBJECT')|(z.right_entity=='OBJECT')|(z.left_segments==2)|(z.right_segments==2)
 prev=obj(old);cur=obj(w)
 guided=w.quality.isin(['Transition','Core']);before=old.quality.isin(['Transition','Core'])
 frame['windows']=1;frame['old_guided']=before;frame['guided']=guided
 frame['old_obj']=prev;frame['obj']=cur;frame['gain']=cur&~prev;frame['loss']=prev&~cur
 frame['guided_gain']=guided&~before;frame['guided_loss']=~guided&before
 ids=ev[['uid','arm','plan_id','proxy','a','b','ef','effective']].copy()
 frame['proxy']=False;frame['moving_interval']=False
 for typ in GRASP_SOURCES:frame[typ]=False
 for a in arms:
  matched=w.loc[(w[a+'_entity']=='OBJECT')&w.physical,['episode_uid',a+'_plan_id','t',a+'_until']].reset_index()
  matched.columns=['idx','uid','plan_id','t','until']
  matches=matched.merge(ids[ids.arm==a],on=['uid','plan_id'],validate='many_to_one')
  assert (matches.t>=matches.a).all() and (matches.t<matches.until).all()
  for name,z in matches.groupby('proxy'):
   frame.loc[z.idx,name]=True
  frame.loc[matches.idx,'proxy']=True
  frame.loc[matches.loc[matches.t<=matches.b,'idx'],'moving_interval']=True
  assert len(matches)==ev[ev.arm==a].effective.sum()
 frame['proxy_from_eef']=frame.proxy&before&~prev
 frame['proxy_new']=frame.proxy&~before
 frame['proxy_prev_obj']=frame.proxy&prev
 out=frame.groupby(w.task_name).sum()
 out.to_csv(D/'coverage.csv')
 stats=dict(windows=out.sum().astype(int).to_dict(),quality=w.quality.value_counts().to_dict(),tasks=int((out.proxy>0).sum()),accepted=len(ev),candidates=len(events),effective=int((ev.effective>0).sum()),episodes=int(ev[ev.effective>0].uid.nunique()))
 print(stats,flush=True)
 print(out.loc[['deposit_coin','fasten_screws']].to_string(),flush=True)
 (D/'summary.json').write_text(json.dumps(stats,indent=2))
 return ev[ev.effective>0]
def gallery(events):
 eps=pd.read_parquet(M/'episodes.parquet').set_index('episode_uid')
 sheets=[]
 for task,group in events.groupby('task'):
  for row in group.nlargest(1,'effective').itertuples():
   uid=row.uid;sc=side(uid,True);s=spec(uid,True)[int(row.plan_id)-1]
   p,_=curve(sc.pm,s);p=np.rint((p+.5)*[2,1.875]-.5).astype(int)
   out=[]
   with h5py.File(eps.loc[uid].episode_path) as f:
    for t in [row.a,(row.a+row.b)//2,row.b]:
     im=canvas(f,t);x,y=p[t-row.a]
     mask=sc.mask(row.ef,t)
     if mask is not None:cv2.drawContours(im,cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,green,1)
     cv2.circle(im,(x,y),3,(255,255,255),1)
     x0,y0=np.clip(x-75,0,490),np.clip(y-60,0,360)
     out.append(cv2.resize(im[y0:y0+120,x0:x0+150],(230,184)))
    sheet=np.vstack([np.zeros((30,690,3),'u1'),np.hstack(out)])
    cv2.putText(sheet,f'{task}   {uid[-3:]}   {row.a} - {row.b}    {row.proxy}',(5,21),0,.56,(200,245,255),1,cv2.LINE_AA)
    sheets.append(sheet)
 for i in range(0,len(sheets),5):
  Image.fromarray(np.vstack(sheets[i:i+5])).save(X/('examples_%d.jpg'%(i//5)),quality=96)
if __name__=='__main__':gallery(report())
