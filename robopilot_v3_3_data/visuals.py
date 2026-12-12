from gpm import *
from windows import timelines
import imageio_ffmpeg as ff
import concurrent.futures as futures
FONT=cv2.FONT_HERSHEY_SIMPLEX
def text(im,s,pt,c=(255,255,255),scale=.5):
 cv2.putText(im,s,pt,FONT,scale,(0,0,0),3,cv2.LINE_AA)
 cv2.putText(im,s,pt,FONT,scale,c,1,cv2.LINE_AA)
def writer(p,wh,fps):
 w=ff.write_frames(str(p),wh,fps=fps,codec='libx264',quality=7,output_params=['-threads','1','-preset','veryfast'])
 next(w);return w
def heat(a,wh=(160,128)):
 return cv2.applyColorMap(cv2.resize(np.uint8(np.clip(a*255,0,255)),wh,interpolation=cv2.INTER_NEAREST),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
def grid(g,v):
 rows=[]
 for a,arm in enumerate(arms):
  tiles=[]
  for j,key in enumerate(['Pre','Object','Post','Active']):
   ix=a*4+j;tile=heat(g[ix,:32])
   text(tile,arm[0].upper()+' '+key+('' if v[ix].any() else ' | NA'),(5,15),scale=.4)
   tiles.append(tile)
  rows.append(np.hstack(tiles))
 return np.vstack(rows)
def strip(d,n):
 out=np.zeros((110,960,3),'uint8');colors=dict(Idle=(86,94,105),Unknown=(48,43,48),Pre=(36,174,238),Interaction=(253,160,51),Post=(86,211,153),Completed=(156,116,240))
 for i,a in enumerate(arms):
  text(out,a.title(),(8,24+30*i))
  for t in range(n):
   x=70+int(880*t/n);y=8+30*i
   out[y:y+22,x:70+int(880*(t+1)/n)]=colors[d[a]['label'][t]]
   if d[a]['hold'][t]:out[y+16:y+21,x:x+1]=255
 for i,(k,c) in enumerate(colors.items()):text(out,k,(10+i*132,96),c)
 text(out,'White = hold',(810,96))
 return out
def render(r,folder=None):
 u=r['episode_uid'];sc=Sidecar(u);base=folder or R/'pilot_visualizations';dst=base/u
 dst.mkdir(exist_ok=True,parents=True);n=sc.n;fps=r['frequency']
 z=dict(np.load(sc.dir/'eef_tracks.npz'));d=timelines(sc)
 stripim=strip(d,n);cv2.imwrite(str(dst/'timeline.png'),stripim[:,:,::-1])
 with np.load(sc.dir/'object_tracks.npz') as f:tr=dict(f)
 assoc=load(sc.dir/'arm_object_associations.json');masks={}
 for a in assoc:
  ef=a['effect_id']
  with np.load(sc.dir/'object_masks'/(ef+'.npz')) as f:masks[ef]=dict(f)
 frames={0:'start'}
 for a in arms:
  seq=sc.schedule[a]
  for j,x in enumerate(seq):
   frames.setdefault(x['start'],'interaction');frames.setdefault(x['issue'],'plan')
   if x['holds']:frames[x['holds'][0][0]]='hold'
   if x['until']>x['post_end']:frames[x['until']]='completed'
   if j+1<len(seq) and seq[j+1]['issue']<=x['until']+32:frames[max(x['issue'],min(x['until'],seq[j+1]['issue']-24))]='cross'
 for x in assoc:
  if x['reasons']:frames[sum(x['candidate'])//2]='degraded'
 wh=tuple(r['camera_shape'][:2][::-1]);writers=[writer(dst/(k+'.mp4'),wh,fps) for k in ('head','eef','objects')]
 thumbs=[];examples={}
 with h5py.File(r['episode_path'],'r') as h:
  for i,raw in enumerate(h['vision/cam_head/colors'][:]):
   im=decode(raw);eef=overlay(im.copy(),z,i);obj=im.copy()
   for a in assoc:
    l,b=a['candidate'];ef=a['effect_id']
    if not l<=i<=b:continue
    k=i-l;mk=masks[ef];lo,hi=mk['offsets'][k:k+2]
    if lo==hi:
     text(obj,ef+' occluded / unknown',(8,70+int(ef[1:])*14),scale=.4);continue
    m=cv2.imdecode(mk['png'][lo:hi],0)>0
    obj[m]=.55*obj[m]+[0,110,50]
    pts=tr[ef+'_point_tracks'][k][tr[ef+'_point_visibility'][k]]
    for pt in np.rint(pts).astype(int):cv2.circle(obj,pt,1,(255,255,60),-1)
    rep=np.rint(tr[ef+'_representative_track'][k]).astype(int)
    text(obj,a['object_id'],tuple(rep+[6,-9]),scale=.42)
   for j,a in enumerate(arms):text(obj,a+' '+d[a]['label'][i],(12+300*j,26))
   for w,image in zip(writers,[im,eef,obj]):w.send(np.ascontiguousarray(image))
   if i not in frames:continue
   kind=frames[i];ids=[sc.active(a,i) for a in arms]
   if len(thumbs)<5 and kind in ('interaction','hold','degraded','start'):thumbs.append(cv2.resize(overlay(obj.copy(),z,i),(320,240)))
   if kind in examples:continue
   examples[kind]=dict(t=i,ids=ids)
   plan=cv2.resize(im,(640,512));maps=sc.conditions(ids)['complete_plan']
   for j,layer in enumerate(maps):
    alpha=cv2.resize(layer[:32],(640,512))[...,None]
    color=[[0,170,255],[255,207,38],[0,255,170],[246,110,216],[255,148,48],[176,155,255]][j]
    plan=(plan*(1-alpha)+alpha*color).astype('uint8')
   text(plan,f'{kind}   t={i}   {ids}',(12,24))
   panels=np.vstack([grid(*sc.gpm(ids,i+dt)) for dt in (16,32)])
   picture=np.hstack([plan,panels]);text(picture,'+16',(650,121));text(picture,'+32',(650,377))
   cv2.imwrite(str(dst/(kind+'.jpg')),picture[:,:,::-1])
   if any(ids) and not (dst/'resolution.png').exists():
    pts=[p for pid in ids if pid for key in keys if (p:=sc.plans[pid][key+'_path'])]
    small=min(pts,key=lambda p:np.linalg.norm(np.ptp(p,axis=0)))
    pair=np.hstack([heat(line(small,h,w),(400,320)) for h,w in [(16,20),(32,40)]])
    text(pair,'16 x 20',(8,20));text(pair,'32 x 40',(408,20))
    cv2.imwrite(str(dst/'resolution.png'),pair[:,:,::-1])
 for w in writers:w.close()
 save(dst/'examples.json',examples)
 if thumbs:cv2.imwrite(str(dst/'review.jpg'),np.hstack(thumbs)[:,:,::-1])
 return u
if __name__=='__main__':
 from process import pilot
 with futures.ProcessPoolExecutor(10) as pool:print(len(list(pool.map(render,pilot(episodes())))))
