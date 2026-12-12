from common import *
from PIL import Image
from steer_s1.dataloader.utils.visual_prompt import VisualPromptConfig,render_visual_prompts
import h5py
u='swap_T__episode_0000049'
r=next(x for x in episodes() if x['episode_uid']==u)
with h5py.File(r['episode_path'],'r') as f:im=Image.fromarray(decode(f['vision/cam_head/colors'][2]))
p=np.load(A/u/'eef_tracks.npz')['left_tcp_2d'][2:35:4]/[640,480]
cfg=VisualPromptConfig(enabled=True,bbox_trajectory_joint_probability=1.0,append_guidance_text=True)
for show in [False,True]:
 s=dict(video=[im.copy()],prompt=r['instruction'],bbox_canvas_sequence=np.zeros((1,1,1,4)),bbox_valid_sequence=np.zeros((1,1,1),bool),point_canvas_sequence=np.zeros((1,1,1,2)),point_valid_sequence=np.zeros((1,1,1),bool),traj_canvas_sequence=np.stack([p,p])[None],traj_valid_sequence=np.stack([np.full(len(p),show),np.zeros(len(p),bool)])[None])
 o=render_visual_prompts(s,cfg,multiview=False)
 diff=np.any(np.array(o['video'][0])!=np.array(im),2).sum()
 print(show,o['visual_prompt_spatial'],o['visual_prompt_traj'],diff,o['prompt'])
 assert bool(diff)==show
