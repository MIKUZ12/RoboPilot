from entities import *
from common import decode
import h5py

def review():
    paths=pd.read_parquet(OLD/'episodes.parquet',columns=['episode_uid','episode_path']).set_index('episode_uid').episode_path
    by={}
    for r in load(REPORT/'early_results.json'):
        if r['reason']=='accepted':by.setdefault(r['uid'].split('__')[0],[]).append(r)
    print({task:len(v) for task,v in by.items()})
    tiles=[]
    for task,items in by.items():
        for r in [min(items,key=lambda x:x['iou']),items[len(items)//2]]:
            uid=r['uid'];x,y=r['start_xy']
            with h5py.File(paths.loc[uid],'r') as f:
                cam=f['vision/cam_head/colors'];start=decode(cam[r['issue']]);later=decode(cam[r['original']])
            m=cv2.imread(str(OUT/uid/r['file']),0)>0;im=start.copy()
            im[m]=im[m]*.5+[0,126,51]
            h,w=m.shape;x=int((x+.5)*w/320);y=int((y+.5)*h/256)
            x=np.clip(x-56,0,w-112);y=np.clip(y-53,0,h-106)
            row=np.zeros((134,336,3),'uint8')
            row[28:]=np.hstack([z[y:y+106,x:x+112] for z in (start,im,later)])
            cv2.putText(row,task+' '+uid[-3:]+'/'+r['ref'],(5,19),0,.44,(222,233,248),1,cv2.LINE_AA);tiles.append(row)
    cv2.imwrite(str(REPORT/'visualizations/issue_masks.jpg'),np.vstack([np.hstack(tiles[k:k+2]) for k in range(0,len(tiles),2)])[:,:,::-1])
if __name__=='__main__':review()
