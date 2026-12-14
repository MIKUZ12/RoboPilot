"""Make each VS Code preview a regular file. Keep the original evaluation videos."""
from concurrent.futures import ThreadPoolExecutor
import os, subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]).absolute()
ff=os.environ['FFMPEG']
def transcode(src,dst,codec):
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix('.tmp'+dst.suffix)
    subprocess.run([ff,'-nostdin','-v','error','-xerror','-y','-threads','2','-i',str(src),'-an','-threads','3','-pix_fmt','yuv420p','-g','50',*codec,str(tmp)],check=True)
    subprocess.run([ff,'-nostdin','-v','error','-xerror','-threads','2','-i',str(tmp),'-f','null','-'],check=True)
    tmp.replace(dst)
    assert dst.is_file() and not dst.is_symlink()
def convert(src):
    orig=src.resolve()
    if src.is_symlink():
        transcode(orig,src,['-c:v','libx264','-profile:v','baseline','-level:v','3.1','-preset','veryfast','-crf','16','-movflags','+faststart'])
    webm=src.with_suffix('.webm')
    if not webm.exists() or src.stat().st_mtime_ns>webm.stat().st_mtime_ns:
        transcode(orig,webm,['-c:v','libvpx','-deadline','realtime','-cpu-used','5','-crf','9','-b:v','1800k'])
    return webm
sources=sorted(root.glob('videos/*/*.mp4'))+list(root.glob('*.mp4'))
with ThreadPoolExecutor(8) as pool:
    outputs=list(pool.map(convert,sources))
print(root,'verified',len(outputs),'regular WebM files.',outputs[0],flush=True)
