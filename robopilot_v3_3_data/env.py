from common import *
import subprocess,sys,importlib.metadata as md,importlib.util as iu
import torch,h5py
from openwam.dataloader.robodojo import RoboDojoDataset,read_calibrated_eef20
def git(p,*args):return subprocess.check_output(['git','-C',str(p),*args],text=True).strip()
ck=BASE/'ckpt/OpenWAM_alpha'
task='stack_blocks'
ds=RoboDojoDataset(H,dataset_root=H,task_name=task,normalize_mode=None,unify_action_map=['0-9','34-43'])
s=ds[0]
eef=read_calibrated_eef20(s['episode_path'],ds.calibration,0,33)
ix=np.r_[0:10,34:44]
assert np.array_equal(eef[1:],s['action'].numpy()[:,ix]) and np.array_equal(eef[:1],s['proprio'].numpy()[:,ix])
assert s['video'][0].size==(320,384) and len(s['video'])==9
gpu=torch.cuda.is_available()
if gpu: assert torch.ones(2,device='cuda').sum().item()==2
info=dict(branch=git(ROOT,'branch','--show-current'),upstream=git(ROOT,'rev-parse','origin/main'),OpenWAM=git(ROOT.parent/'alpha-src','rev-parse','HEAD'),python=sys.version,executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],data=H,annotations=J,weights=ck/'checkpoint_step_154000.safetensors',bytes=(ck/'checkpoint_step_154000.safetensors').stat().st_size,config=ck/'config.yaml',source='OpenWAM-Alpha-Pretrain-Foundation-Model per local README, not loaded',reader=dict(episode=s['episode_path'],action=s['action'].shape,proprio=s['proprio'].shape,raw=eef.shape,canvas=s['video'][0].size,frames=len(s['video']),achieved_target_exact=True),vision={p:bool(iu.find_spec(p)) for p in ['transformers.models.sam','transformers.models.sam2','transformers.models.sam3','cotracker','segment_anything']},sam2=ROOT.parent/'sam2',tracking='pyramidal Lucas-Kanade with forward-backward rejection and mask checks')
save(R/'environment_manifest.json',info)
(R/'environment_audit.md').write_text('# OpenWAM-α 运行记录\n\n首次实测关闭归一化以逐元素比较 EEF20 与 80D 有效通道。正式归一化另用原生统计。库可导入与权重可用性分开记录。\n\n```json\n'+(R/'environment_manifest.json').read_text()+'\n```\n')
print(info)
