"""Three synchronized cameras. All annotations are composited AFTER observation capture."""
from rt37_jitter_eval.common import X,ARMS,TERRA
import cv2, numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from textwrap import wrap
def out_group(p):return p.parents[2].name.upper()
W,H=1056,720
C=((30,234,216),(255,141,100))
DARK=(16,29,43)
LIGHT=(235,243,250)
YELLOW=(255,217,77)
@lru_cache(32)
def font(size,bold=False):
    return ImageFont.truetype(str(X/'assets/fonts'/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
def text(im,xy,s,size,color=LIGHT,bold=False,limit=None):
    f=font(size,bold)
    if limit:
        while f.getlength(s)>limit and size>11:
            size-=1;f=font(size,bold)
        if f.getlength(s)>limit:
            while f.getlength(s+'...')>limit:s=s[:-1]
            s+='...'
    im.text(xy,s,font=f,fill=color)
def tag(frame,x,y,string,color):
    s=str(string)[:30]
    sz=cv2.getTextSize(s,cv2.FONT_HERSHEY_SIMPLEX,.45,1)[0][0]
    x=int(np.clip(x,1,frame.shape[1]-sz-13));y=int(np.clip(y,20,frame.shape[0]-4))
    cv2.rectangle(frame,(x,y-20),(x+sz+10,y+1),DARK,-1)
    cv2.putText(frame,s,(x+5,y-5),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
def pixels(line):
    return np.rint(np.clip(np.asarray(line),-2,3)*[704,528]-.5).astype('int32')

class Film:
    def __init__(self,out,task,seed,prompt,limit):
        self.task,self.seed,self.prompt,self.limit=task,seed,prompt,limit
        self.n=0
        self.path=out/'replay.mp4'
        self.temp=out/'replay.partial.mp4'
        self.ff=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{W}x{H}','-framerate','10','-i','-','-an','-vcodec','libx264','-threads','3',
            '-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(self.temp)],stdin=subprocess.PIPE)
    def plan(self,decision):
        self.cur=decision
        self.g=decision['guide']
        panel=Image.new('RGB',(W,H-528),DARK)
        draw=ImageDraw.Draw(panel)
        text(draw,(17,9),'ROBOPILOT  V3.7     /     ROBOTWIN   '+out_group(self.path)+'     /     '+self.task+'     /     '+str(self.seed),15,(149,190,211),True,741)
        text(draw,(17,38),'TASK',13,(152,181,202),True)
        for i,s in enumerate(wrap(self.prompt,94)[:3]):text(draw,(113,33+21*i),s,17,LIGHT,False,924)
        text(draw,(17,105),('TERRA' if TERRA else 'INPUT'),13,YELLOW,True)
        text(draw,(113,99),self.g['subtask'],19,YELLOW,True,924)
        for i,a in enumerate(ARMS):
            info=decision['active'][a]
            kinds=' + '.join(e['kind'] for e in info['entities'])
            how=self.g[a]['update'].upper() if TERRA else 'NO PLAN'
            txt=a.upper()+'   '+how+('    '+kinds if kinds else '')
            text(draw,(17+320*i,139),txt,14,C[i],True,305)
        text(draw,(682,139),('Colored arrows = plan    /    White = TCP' if TERRA else 'White = executed TCP'),14,LIGHT,False,353)
        text(draw,(17,166),('gpt-6.1-terra    |    visual plan ' if TERRA else 'No planner    |    action chunk ')+str(decision['chunk']+1)+'    |    32 actions per chunk',13,(167,192,211))
        import os
        info=decision['planner']
        badge=('DEV 1  /  START' if info['version']==0 else ('FROZEN V3' if info['version']==3 else 'DEV '+str(info['version']+1))+'   /   LAST '+str(info['previous_score'])+'/1')
        text(draw,(792,166),badge,13,LIGHT,True,248)
        self.panel=np.array(panel)
    def compose(self,images,trace,step,finish=None):
        f=np.empty((H,W,3),'uint8')
        f[:528,:704]=cv2.resize(images[0],(704,528))
        for i in range(2):
            f[i*264:(i+1)*264,704:]=cv2.resize(images[i+1],(352,264))
        f[528:]=self.panel
        view=f[:528,:704]
        tag(view,9,29,'HEAD',LIGHT)
        tag(f,714,29,'LEFT WRIST',C[0])
        tag(f,714,293,'RIGHT WRIST',C[1])
        for obj in self.g['targets']:
            (x,y),(u,v)=pixels(np.asarray(obj['box']).reshape(2,2))
            cv2.rectangle(view,(x,y),(u,v),YELLOW,2,cv2.LINE_AA)
            tag(view,x,y-1,obj['label'],YELLOW)
        for i,a in enumerate(ARMS):
            for seg in self.cur['active'][a]['entities']:
                pts=pixels(seg['points'])
                thick=4 if seg['kind']=='OBJECT' else 3
                cv2.polylines(view,[pts],False,DARK,thick+2,cv2.LINE_AA)
                cv2.polylines(view,[pts],False,C[i],thick,cv2.LINE_AA)
                for p in pts[:-1]:cv2.circle(view,p,3,C[i],-1,cv2.LINE_AA)
                if len(pts)>1:
                    p,q=pts[-2:]
                    cv2.arrowedLine(view,p,q,C[i],3,cv2.LINE_AA,tipLength=min(1,13/max(1,np.linalg.norm(q-p))))
                else:cv2.circle(view,pts[0],4,C[i],-1)
            pp=pixels([p[i] for p in trace[-65:]])
            if len(pp)>1:
                cv2.polylines(view,[pp],False,DARK,4,cv2.LINE_AA)
                cv2.polylines(view,[pp],False,(253,253,253),2,cv2.LINE_AA)
            cv2.circle(view,pp[-1],7,DARK,-1,cv2.LINE_AA)
            cv2.circle(view,pp[-1],6,C[i],-1,cv2.LINE_AA)
            cv2.circle(view,pp[-1],3,LIGHT,-1,cv2.LINE_AA)
        color=LIGHT if finish is None else ((72,231,151) if finish=='SUCCESS' else (255,155,121))
        label=(finish or 'STEP')+'   '+str(step)+' / '+str(self.limit)
        cv2.putText(f,label,(794,551),cv2.FONT_HERSHEY_SIMPLEX,.55,color,1,cv2.LINE_AA)
        cv2.rectangle(f,(704,700),(1038,704),(54,76,94),-1)
        cv2.rectangle(f,(704,700),(704+int(334*step/self.limit),704),color,-1)
        if finish:tag(view,10,509,finish,color)
        raw=f.tobytes()
        for _ in range(10 if finish else 1):
            self.ff.stdin.write(raw)
            self.n+=1
    def close(self,ok):
        self.ff.stdin.close()
        code=self.ff.wait(timeout=90)
        if code:raise RuntimeError('ffmpeg '+str(code))
        if ok:self.temp.replace(self.path)
