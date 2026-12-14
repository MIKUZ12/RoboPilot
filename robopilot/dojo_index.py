"""Create a browseable index of all completed RoboDojo camera videos on vePFS."""
import csv,os,json,re
from pathlib import Path
from PIL import Image, ImageDraw
root=Path(os.environ["OUT"])
rows=list(csv.DictReader((root/'closed.csv').open()))
thumbs=Image.new('RGB',(5*264,7*222),'#152233')
pen=ImageDraw.Draw(thumbs)
files=[]
for i,row in enumerate(rows):
    if not row.get('result'):continue
    directory=Path(row['result']).parent
    task=row['task']
    clipdir=root/'videos'/task
    clipdir.mkdir(exist_ok=True,parents=True)
    for p in directory.glob('*.mp4'):
        link=clipdir/p.name
        if link.is_symlink() and link.resolve()!=p.resolve():link.unlink()
        if not link.exists():link.symlink_to(p)
    log=Path(row['sim'])
    obs=Image.open(log/'frame0000.png').crop((0,0,640,480))
    x=(i%5)*264+4
    y=(i//5)*222+4
    thumbs.paste(obs.resize((256,192)),(x,y))
    pen.text((x,y+193),task+'   '+row['score'],fill='white',font_size=12)
    files.append((task,len(list(clipdir.glob('*.mp4')))))
thumbs.save(root/'initial_frames.jpg',quality=91)
print('Tasks',len(files),'Videos',sum(n for _,n in files))
