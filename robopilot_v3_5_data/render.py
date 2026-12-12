from entities import *
from entity_dataset import EntityDataset
import pyarrow.parquet as pq
V=REPORT/'visualizations'
COLORS=[(63,224,244),(255,174,60)]
def label(img,text,x,y,sz=.48,color=(215,229,243)):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,color,1,cv2.LINE_AA)
def draw(ds,i,key):
    r=ds.table.slice(int(i),1).to_pylist()[0];s=ds[int(i)]
    image=np.array(s['video'][0])[:256].copy()
    length=s['entity_types'].shape[1]
    rows=max(1,(length+3)//4)
    canvas=np.full((max(394,84+308*rows),1690,3),(14,23,37),np.uint8)
    label(canvas,r['episode_uid']+'    t='+str(r['t'])+'      '+key,16,23,.53)
    label(canvas,'Head RGB / ordered paths',18,52);label(canvas,'Complete plans',388,52);label(canvas,'+16  remaining / active',830,52);label(canvas,'+32  remaining / active',1260,52)
    for a,arm in enumerate(arms):
        c=COLORS[a]
        for j,kind in enumerate(s['entity_types'][a].tolist()):
            if not kind:continue
            pts=s['entity_paths'][a,j][s['point_present'][a,j]].numpy()
            pts=np.rint(pts).astype('i')
            cv2.polylines(image,[pts],False,c,2,cv2.LINE_AA)
            cv2.circle(image,pts[0],3,c,-1)
            if len(pts)>1:cv2.arrowedLine(image,pts[-2],pts[-1],c,2,cv2.LINE_AA,tipLength=.24)
            label(image,str(j+1),int(pts[-1,0])+3,int(pts[-1,1]),.43,c)
        for k in range(rows):
            y=65+154*(a*rows+k)
            for j in range(k*4,min(k*4+4,length)):
                ty=int(s['entity_types'][a,j]);x=388+(j%4)*104
                name=['--','EEF','OBJ'][ty]
                label(canvas,arm[0].upper()+str(j+1)+' '+name,x,y+15,.41,c)
                if ty:
                    h=s['entity_plans'][a,j,:32].numpy()
                    canvas[y+26:y+106,x:x+100]=np.uint8(cv2.resize(h,(100,80))[:,:,None]*np.array(c))
            for z in range(2):
                x0=824+z*430
                for j in list(range(k*4,min(k*4+4,length)))+([length] if k==0 else []):
                    x=x0+84*(4 if j==length else j%4)
                    label(canvas,'active' if j==length else str(j+1),x+4,y+15,.42,c)
                    h=s['future_gpm_target'][z,a,j,:32].numpy()
                    ok=bool(s['future_gpm_valid'][z,a,j].any())
                    canvas[y+26:y+90,x:x+80]=cv2.applyColorMap(cv2.resize(np.uint8(h*255),(80,64)),cv2.COLORMAP_INFERNO)[:,:,::-1] if ok else [37,49,66]
                    if not h.any():label(canvas,'done' if ok else 'N/A',x+20,y+65,.43)
    canvas[70:326,20:340]=image
    for i in range(2):
        name=sequence_name(s,i)
        label(canvas,('L  ' if i==0 else 'R  ')+name[:47]+(' ...' if len(name)>47 else ''),18,350+22*i,.38,COLORS[i])
    cv2.imwrite(str(V/(key+'.jpg')),canvas[:,:,::-1])
def sequence_name(s,i):
    return ' > '.join(['','EEF','OBJ'][k] for k in s['entity_types'][i].tolist() if k) or 'none'
def main(pilot):
    folder=HERE/'state'/'pilot' if pilot else INDEX
    log=load(REPORT/('pilot_checks.json' if pilot else 'loader_checks.json'))['rows']
    ds=EntityDataset(manifest=folder/'windows.parquet')
    keys=['left_switch','recovered'] if pilot else ['both_objects','left_switch','left_release','right_occlusion','none','recovered','long','cross','tail','match_and_pick_from_conveyor','play_Xylophone']
    if not pilot:keys+=list(k for k in log if k.startswith('multiple_'))[:2]
    for key in keys:
        if key in log:draw(ds,log[key]['index'],('pilot_' if pilot else '')+key)
    if not pilot:
        p=pd.read_parquet(INDEX/'plans.parquet')
        tours=p[p.pattern=='EEF-OBJECT-EEF-OBJECT-EEF']
        if not tours.empty:
            r=tours.iloc[0]
            offset=np.flatnonzero(ds.table['episode_uid'].to_pandas()==r.episode_uid)[0]
            times=side(r.episode_uid).schedule[r.plan_id]['times']
            for k,j in [('first',1),('connector',2),('second',3)]:
                draw(ds,offset+times[j]['lo'],'transfer_'+k)
if __name__=='__main__':main('--pilot' in sys.argv)
