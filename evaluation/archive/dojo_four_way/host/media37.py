"""Synchronized source views + effective static plans + measured gripper trail. Retain the terminal frame."""
from memory37 import *
import subprocess,cv2,numpy as np,textwrap,sys
cv2.setNumThreads(1)
FON=cv2.FONT_HERSHEY_SIMPLEX;L=cv2.LINE_AA
WHITE=(246,249,247);MUTED=(200,187,174);BG=(36,29,18);AQUA=(183,233,61);CORAL=(76,135,255)
def caption(im,msg,xy,sz=.51,c=WHITE,bold=1):
    cv2.putText(im,msg,xy,FON,sz,c,bold,L)
def path(im,points,color,width=2,arrow=True):
    points=np.asarray(points,dtype=np.float32)
    if len(points)<2:return
    p=np.clip(np.rint(points),-9999,9999).astype(np.int32)
    cv2.polylines(im,[p],False,(22,25,20),width+2,L)
    cv2.polylines(im,[p],False,color,width,L)
    if arrow:
        for a in p[-2::-1]:
            if np.linalg.norm(p[-1]-a)>8:
                cv2.arrowedLine(im,tuple(a),tuple(p[-1]),color,width,L,tipLength=min(.74,9/max(2,np.linalg.norm(p[-1]-a))))
                break
        cv2.circle(im,tuple(p[0]),3,color,-1,L)

from stage import DE,DL,DH
from PIL import Image,ImageFont,ImageDraw
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from review37 import project,xyz
from audit37 import item
from math import floor
SIZE=(960,704)
BG=(32,27,22);MUTED=(207,190,166);WHITE=(244,249,247);AQUA=(192,229,65);CORAL=(69,161,255);PURPLE=(246,177,209)
@lru_cache(None)
def font(size,cjk,bold):
    return ImageFont.truetype('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'if cjk else '/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold'if bold else '')+'.ttf',size)
def typeset(im,x,y,string,size=15,color=WHITE,bold=False,width=898,maxlines=1):
    import re
    words=re.findall(r'[\x20-\x7e]+|[^\x20-\x7e]',str(string).replace('\n',' '))
    draw=ImageDraw.Draw(im)
    sx=x;line=1
    for word in words:
        f=font(size,not word.isascii(),bold)
        for token in (re.findall(r'\S+\s*|\s+',word)if word.isascii()else[word]):
            w=draw.textlength(token,font=f)
            if x+w>sx+width-18:
                if line==maxlines:
                    draw.text((x,y),'…',font=font(size,False,bold),fill=color[::-1]);return
                x=sx;y+=size+3;line+=1
            draw.text((x,y),token,font=f,fill=color[::-1])
            x+=w
def backdrop(res,b,plan):
    im=Image.new('RGB',SIZE,BG[::-1]);d=ImageDraw.Draw(im)
    exe=b['execution'];direct=b['route']=='KEYPOSE'
    color=PURPLE if direct else AQUA
    d.rounded_rectangle((12,8,112,35),radius=5,fill=color[::-1])
    typeset(im,21 if direct else 38,11,'KEYPOSE' if direct else 'WAM',16,BG,True)
    typeset(im,128,11,res['task'].replace('_',' '),17,WHITE,True,330)
    typeset(im,460,12,('可读训练示范' if res['column']=='read'else '纯技能')+'   /   布局 %02d   /   '%res['layout']+['练习 1','练习 2','终测 W','终测 H'][res['attempt']-1],14,MUTED,False,293)
    typeset(im,16,535,'TERRA',14,color,True)
    typeset(im,93,531,b['subtask'],16,WHITE,True,866,2)
    typeset(im,16,578,'决策',14,MUTED)
    typeset(im,93,575,exe['reason'],15,WHITE,False,866,2)
    d.line((15,620,943,620),fill=(55,63,75))
    for k,side in enumerate(['left','right']):
        z=plan['segments'][k]
        op='HOLD' if direct else 'IDLE'
        if z:
            if direct:op='DIRECT'
            else:op='KEEP' if int(plan['plans'][side].split('_')[-1])!=b['decision'] else 'ISSUE'
        parts=''.join({'EEF':'E','OBJECT':'O','KEYPOSE':'K'}[seg['entity']]for seg in z['segments'])if z else '-'
        typeset(im,16+225*k,630,side.upper()+'   '+op+'   '+parts,14,(AQUA,CORAL)[k],True)
    if direct:
        text='点为关键姿态　白线为实测　'+('本块限长，下一块再规划' if exe['schedule']['truncated'] else '本块按序执行')
    else:text='E 指尖　O 物体　蓝框为提议　绿边为发布时参考　白线为实测'
    typeset(im,475,630,text,14,MUTED)
    typeset(im,16,663,('预期　'+exe['check']['expect']),14,MUTED,False,720)
    return np.asarray(im)[:,:,::-1].copy()
def draw(base,h,left,right,b,plan,coords,opens,idx,limit,terminal,score):
    board=base.copy();head=cv2.resize(h,(640,480));direct=b['route']=='KEYPOSE'
    if not direct:
        if plan.get('reference_edges'):
            cv2.drawContours(head,plan['reference_edges'],-1,(98,244,166),1,L)
        for k,box in enumerate(b['boxes']):
            if box is None:continue
            x,y,x1,y1=np.rint(np.array(box)*[640,720,640,720]).astype(int)
            cv2.rectangle(head,(x,y),(x1,y1),(18,24,35),3,L)
            cv2.rectangle(head,(x,y),(x1,y1),(255,190,97),1,L)
            caption(head,'#'+str(k),(x+2,max(y-4,15)),.42,(255,204,121),1)
    for k,seg in enumerate(plan['segments']):
        color=(AQUA,CORAL)[k]
        if seg:
            for e in seg['segments']:
                pts=(np.asarray(e['path'])+.5)*[2,480/256]
                path(head,pts,color,3 if e['entity']=='OBJECT' else 2)
                mark=pts if e['entity']=='OBJECT' else []
                if e['entity']=='KEYPOSE':mark=pts[[z['end'] for z in b['execution']['schedule']['schedule'] if z['end']<=32]]
                for pt in mark:cv2.circle(head,tuple(np.rint(pt).astype(int)),4,WHITE,1,L)
        path(head,coords[max(0,idx-72):idx+1,k],WHITE,2,False)
        uv=tuple(np.clip(np.rint(coords[idx,k]),-10000,10000).astype(int))
        cv2.circle(head,uv,6,(17,24,25),-1,L);cv2.circle(head,uv,5,color,2,L)
    board[44:524,:640]=head
    for k,img in enumerate([left,right]):
        wrist=cv2.resize(img,(320,240))
        cv2.rectangle(wrist,(0,0),(320,23),BG,-1)
        caption(wrist,['LEFT WRIST','RIGHT WRIST'][k],(9,16),.43,[AQUA,CORAL][k])
        caption(wrist,'OPEN %3d%%'%np.clip(round(100*opens[idx,k]),0,100),(219,16),.43,WHITE)
        board[44+k*240:44+(k+1)*240,640:]=wrist
    caption(board,'B%02d     %4d / %4d'%(idx//32,idx+1,limit),(765,28),.49,WHITE)
    caption(board,(score if terminal else b['execution']['check']['mode'].upper()+'   '+b['execution']['check']['fault'].upper())[:26],(724,681),.44,WHITE)
    cv2.rectangle(board,(0,699),(max(1,round(960*(idx+1)/limit)),703),PURPLE if direct else AQUA,-1)
    return board
def name(root,slot,k):
    t=read(root/'selection.json')['cases'][slot]
    return root/'reports/录像'/t['task']/('布局-%02d'%t['layout'])/('01_纯技能'if t['column']=='solo'else '02_技能和训练示范')/(['01_练习_WAM','02_练习_允许接管','03_终测_WAM','04_终测_允许接管'][k-1]+'.mp4')
def render(args):
    slot,k=args
    p=item(DE,slot,k);save=name(DE,slot,k)
    res=read(p/'scored.json');blocks=read(p/'blocks.json')
    plans=[read(p/'terra'/('input_%04d.json'%r['decision'])) for r in blocks]
    edges={}
    for plan in plans:
        refs={e['reference'] for arm in plan['segments'] if arm for e in arm['segments'] if e.get('reference')}
        plan['reference_edges']=[]
        for ref in sorted(refs):
            if ref not in edges:
                mask=cv2.imread(str(p/'terra'/('ref_'+ref+'.png')),0)
                assert mask is not None
                mask=cv2.resize(mask,(640,480),interpolation=cv2.INTER_NEAREST)
                cs,_=cv2.findContours(np.uint8(mask>0),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                edges[ref]=[c for c in cs if cv2.contourArea(c)>=6]
            plan['reference_edges'].extend(edges[ref])
    sources=[v['sha']for v in res['videos']]
    if save.is_file() and save.with_suffix('.json').is_file():
        meta=read(save.with_suffix('.json'))
        assert sha(save)==meta['sha'] and sources==meta['inputs'] and sha(p/'blocks.json')==meta['blocks']
        return save.stat().st_size
    streams=[cv2.VideoCapture(x['path']) for x in res['videos']]
    rate=streams[0].get(cv2.CAP_PROP_FPS)
    assert rate>1 and all(v.get(cv2.CAP_PROP_FPS)==rate for v in streams)
    count=res['frames']
    state=np.load(p/'public.npz')['tcp'].reshape(-1,2,10)
    coords=project(xyz(state));opens=state[:,:,9]
    f=save.with_suffix('.tmp.mp4');save.parent.mkdir(exist_ok=True,parents=True)
    ticks=np.unique(np.round(np.linspace(0,count-1,max(2,round(count/rate*7)))).astype(int)).tolist()
    ff=os.environ['FFMPEG']
    proc=subprocess.Popen([ff,'-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-r',f'{len(ticks)*rate/count:.8f}','-s','960x704','-i','pipe:0','-an','-c:v','libx264','-crf','26','-preset','fast','-pix_fmt','yuv420p','-threads','2','-g','15','-movflags','+faststart',str(f)],stdin=subprocess.PIPE)
    ix=0;cache=None
    selected=set(ticks)
    try:
        for t in range(count):
            assert all(a.grab() for a in streams)
            if t not in selected:continue
            idx=min(t,len(state)-1);i=idx//32
            if cache!=i:
                base=backdrop(res,blocks[i],plans[i]);cache=i
            frame=draw(base,*[a.retrieve()[1]for a in streams],blocks[i],plans[i],coords,opens,idx,res['limit'],t==count-1,
                       ('SUCCESS   ' if res['success']else 'QUIT / RECALC  ' if res.get('score_source') else 'FAILED   ')+('%g / 100'%points(res)))
            proc.stdin.write(frame.tobytes())
            ix+=1
    finally:
        for v in streams:v.release()
        proc.stdin.close()
        assert proc.wait()==0
    assert ix==len(ticks)
    subprocess.run([ff,'-nostdin','-v','error','-xerror','-threads','2','-i',str(f),'-f','null','-'],check=True)
    v=cv2.VideoCapture(str(f));assert int(v.get(7))==ix
    assert abs(ix/v.get(5)-count/rate)<.1
    v.release();f.replace(save)
    write(save.with_suffix('.json'),dict(sha=sha(save),frames=ix,source=count,native_fps=rate,url=save.name,
        duration=count/rate,inputs=sources,blocks=sha(p/'blocks.json'),frame_indices=ticks))
    return save.stat().st_size
def main():
    work=[(s,k) for s in read(DE/'design.json')['cases'] for k in (1,2,3,4)]
    if len(sys.argv)>1:work=[x for x in work if x[0].endswith('_'+sys.argv[1])]
    with ProcessPoolExecutor(max_workers=int(os.getenv('FILM_CPUS','8'))) as pool:
        results=list(pool.map(render,work))
    print('all movies checked',len(results),sum(results))
if __name__=='__main__':main()
