"""Offline GPM reconstruction from multi-camera Terra decision records."""
import csv
import json
import os
from pathlib import Path
import runpy

import cv2
import numpy as np
import torch

from entities import Sequence, arms
from native import reader
from openwam.dataloader.robodojo import map_to_unify
from openwam.dataloader.transforms.multiview import assemble_multiview_layout
from robopilot.dojo_eval import adapter, load
from robopilot.spatial import STATIC, Layout

inverse = runpy.run_path(str(Path(os.environ['T'])/'benchmarks/utils/action_conversion.py'))['eef20d_to_robodojo_link6_16d']
out = Path(os.environ['OUT'])


def read(path):
    return json.loads(path.read_text())


class Recorded(Sequence):
    def __init__(self, folder, log):
        self.folder = folder
        self.schedule, self.static, self.labels, self.refs, self.patch = {}, {}, {}, {}, {}
        for arm, item in zip(arms, log['segments']):
            pid = log['plans'][arm]
            if not pid:
                continue
            self.static[pid] = item
            issue = int(pid.split('_')[1])
            self.schedule[pid] = {'issue': issue}
            for seg in item['segments']:
                key = seg['reference']
                if key:
                    frame, obj = map(int, key.split('_'))
                    self.refs[key] = {'reference_frame': frame}
                    self.labels[key] = 2*frame+obj+1

    def mask(self, key, t):
        return cv2.imread(str(self.folder/f'ref_{key}.png'), 0)


def prepare(info, ds, api):
    folder = Path(info['sim'])/'terra'
    ep = folder/'episode_0000'
    instruction = read(ep/'episode_summary.json')['instruction']
    for log in sorted(folder.glob('input_*.json')):
        meta = read(log)
        i = meta['frame']
        capture = ep/f'codex_workspace/observations/decision_{i:04d}'
        chunk = read(ep/f'chunk_{i:04d}_wam.json')
        tcp = chunk['observed_tcp_poses']['samples'][0]
        grip = chunk['observed_gripper_states']['samples'][0]
        raw = inverse(np.column_stack([tcp,grip]).reshape(20)).reshape(2,8)
        state = {}
        for side,pose in zip(arms, raw):
            state[side+'_ee_pose'] = pose[:7]
            state[side+'_ee_joint_state'] = pose[7:]
        vision = {k:dict(color=cv2.imread(str(capture/(k+'.jpg')))[:,:,::-1])
                  for k in ('cam_head','cam_left_wrist','cam_right_wrist')}
        obs = api._encode_obs(dict(vision=vision,state=state,instruction=instruction))
        rgb = assemble_multiview_layout(obs['images'], list(obs['images']),384,320)
        norm = ds._normalizer.normalize(np.asarray([obs['state']],np.float32))
        y, mask = map_to_unify(norm,ds._unify_dst_index,80)
        static = Recorded(folder,meta).inputs([meta['plans'][a] for a in arms])
        assert static['reference_present'].tolist() == meta['masks']
        x = {k:torch.from_numpy(static[k]) for k in STATIC}
        x.update(first_frame_image=[rgb],prompt=obs['prompt'],proprio=torch.from_numpy(y),
                 proprio_mask=torch.from_numpy(mask)[None])
        yield i,x


@torch.no_grad()
def main():
    model = load()
    api = adapter()
    ds = reader('stack_blocks')
    for variant,suffix in [('object','-object-terra'),('eef','-terra')]:
        base = Path(os.environ['C']+suffix)
        with (base/'closed.csv').open() as f:
            row, = [r for r in csv.DictReader(f) if r['task']=='cover_blocks']
        dest = out/variant
        dest.mkdir(exist_ok=True)
        for i, x in prepare(row,ds,api):
            file = dest/f'gpm_{i:04}.npz'
            if file.exists():
                continue
            y = model.generate(x,steps=10,seed=42+i)
            g = y['future_gpm'][0].float().cpu()
            assert g.shape==(11,2,48,40) and torch.isfinite(g).all() and not g[:,:,32:].any()
            a = ds.denormalize_action(y['action'][0].cpu().numpy())
            assert np.isfinite(a).all()
            layout = Layout.from_present(x['entity_present'][None])
            tmp = file.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, prediction=g.numpy(), input_plan=x['entity_plans'].numpy(),
                                slots=layout.slots[0].numpy(), types=x['entity_types'].numpy(),
                                reference=x['reference_entities'].numpy(), seed=42+i, action=a)
            tmp.replace(file)
            print(variant,i,tuple(g.shape),float(g.max()),flush=True)
        assert len(list(dest.glob('gpm_*.npz')))==int(row['decisions'])


if __name__=='__main__':
    main()
