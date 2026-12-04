"""Inspect already recorded V0 rollouts and checkpoint metadata without model inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from idm_book_data import write_json
from wan_robomaster_v0_data import read, sha

CASES = (
    ('path', 7, 14, 0, 'white_yellow_mug_1'),
    ('order', 8, 5, 0, 'porcelain_mug_1'),
    ('order', 4, 7, 0, 'alphabet_soup_1'),
    ('path', 9, 18, 1, 'black_book_1'),
)


def recorded_history(base):
    episodes = {}
    for path in sorted(base.glob('val_gpu*.log')):
        batch = []
        for line in path.read_text().splitlines():
            if line.startswith('VAL_CLOSED '):
                _, kind, task, demo, route, *_ = line.split()
                episodes[(kind, int(task), int(demo), int(route))] = batch
                batch = []
            elif line.startswith('[task_') and ' {' in line:
                batch.append(json.loads(line[line.index(' {') + 1:]))
    return episodes


def frame_sheet(trace, blocks, output):
    selected = [(t, int(i)) for t in blocks for i in np.flatnonzero(trace['video_at'] == t)]
    if not selected:
        return
    canvas = Image.new('RGB', (4 * 256, len(selected) * 280), '#171717')
    pen = ImageDraw.Draw(canvas)
    for row, (t, i) in enumerate(selected):
        y = row * 280
        for j, k in enumerate((0, 5, 10, 16)):
            x = j * 256
            pen.text((x + 3, y + 3), f'Control step {t + k} | external + wrist', fill='white')
            canvas.paste(Image.fromarray(trace['generated'][i, k]), (x, y + 15))
            canvas.paste(Image.fromarray(trace['real'][i, k]), (x, y + 145))
    canvas.save(output, quality=92)


def one_case(base, out, key, cfg, log):
    kind, task, demo, route, target = key
    tag = f'{kind}_{task}_{demo}_{route}'
    folder = base / 'val_step2000' / kind / f'{task}_{demo}' / str(route)
    blocks, contacts, metric = [read(folder / name)
        for name in ('blocks.json', 'contacts.json', 'metrics.json')]
    assert all(row['t'] == i for i, row in enumerate(contacts, 1))
    assert len(contacts) == metric['steps']
    with np.load(cfg['routes'][route]['path']) as plan:
        true_target = str(target)
        mask = plan['phase'] & (plan['target'] == list(plan['names']).index(true_target))
        phase = np.flatnonzero(mask)
    with np.load(folder / 'trace.npz') as rec:
        trace = {k: rec[k] for k in rec.files}
    by_t = {b['t']: b for b in blocks}
    initial = int(phase[0]) if len(phase) else 0
    expected = max(0, (initial - 1) // 16 * 16)
    approach = max(0, expected - 16)
    physical = [r['targets'][target] for r in contacts]
    near = int(np.argmin([t['near_hand'] for t in physical])) + 1
    near_block = (near - 1) // 16 * 16
    gaps = np.linalg.norm(trace['actual_xyz'] - trace['target_xyz'], axis=1)
    large = np.flatnonzero(gaps[np.arange(16, min(len(gaps), expected + 17), 16)] >= .08)
    first_diverge = int(large[0] * 16 + 16) if len(large) else None
    hit = metric['forensics']['first_collision_step']
    picked = set((0, approach, expected, near_block))
    if first_diverge is not None:
        picked.add(first_diverge - 16)
    if hit is not None:
        picked.add((hit - 1)//16*16)
    windows = []
    all_previews = {e['chunk_index']:e['first_action_preview'] for e in log if
                    'first_action_preview' in e and e.get('phase') == 'infer'}
    applied = [e for e in log if e.get('phase') in ('packed_history_warmup', 'video_action_composition_packed_history_warmup')]
    matched = 0
    for t, b in by_t.items():
        controls = np.asarray(b['actions'])
        t_end = t + len(controls)
        actual = np.asarray([r['action'] for r in contacts[t:t_end]])
        assert np.array_equal(controls, actual)
        preview = all_previews.get(t//16)
        if preview is not None:
            assert np.allclose(np.clip(preview, -1., 1.),controls[0],atol=1e-6)
            matched += 1
        if t not in picked:
            continue
        data = physical[t:t_end]
        grip = controls[:,6]
        w = dict(start=t,end=t_end,target=target,expected_interaction_from=initial,
            end_dist_nearest_target_geom_cm=data[-1]['near_hand']*100,
            nearest_target_geom_cm=min(x['near_hand'] for x in data)*100,
            eef_center_to_object_center_cm=None,relative_orientation_rad=None,
            gripper_model_normalized=None,gripper_controller=grip.tolist(),
            raw_post_adapter_before_clip_step0=preview[6] if preview is not None else None,
            actual_finger_width_mm=None,
            touch_steps=[t+i for i,x in enumerate(data,1) if x['touch']],
            bilateral_steps=[t+i for i,x in enumerate(data,1) if x['bilateral']],
            lifted_steps=[t+i for i,x in enumerate(data,1) if x['lift']],
            max_contact_n=max(r['peak_n'] for r in contacts[t:t_end]),
            end_next_start_xyz_error_cm=float(100*gaps[t_end]),
            end_next_start_uv_error_px=float(np.linalg.norm(trace['actual_uv'][t_end]-trace['ideal_uv'][t_end])),
            next_condition_first_future_gap_cm=float(100*np.linalg.norm(
                trace['actual_xyz'][t_end]-trace['target_xyz'][min(t_end+1,len(gaps)-1)])),
            video_external_cos=b['signed_generated_2d'],executed_external_cos=b['signed_actual_2d'])
        windows.append(w)
    folder_out = out / 'v0_forensics'
    folder_out.mkdir(exist_ok=True)
    picture = folder_out / f'{tag}.jpg'
    frame_sheet(trace, sorted(picked), picture)
    return dict(key=tag,source=str(folder),frame_sheet=str(picture),target=target,
        physical_stage=metric['stage'],expected_interaction_from=initial,closest_control_step=near,
        first_chunk_boundary_gap_ge_8cm=first_diverge,first_collision=hit,
        areas=windows,preview_checks=matched,history_events=len(applied),
        history_examples=[
             {k:e[k] for k in ('phase','committed_frame_count','appended_action_tokens',
                  'dropped_pred_action_tokens','dropped_pred_latent_frames') if k in e}
             for e in applied[:2]],
        original_forensics=metric['forensics'])


def audit(base, out):
    manifest = read(base/'Val-v0-frozen/manifest.json')
    assert sha(base/'Val-v0-frozen/manifest.json') == read(base/'Val-v0-frozen/seal.json')['sha256']
    recorded = recorded_history(base)
    reports = []
    for key in CASES:
        cfg = next(c for c in manifest['cases'] if (c['kind'],c['task'],c['demo'])==key[:3])
        reports.append(one_case(base,out,key,cfg,recorded[key[:4]]))
    all_rows = []
    for rank in range(4):
        rows = [r for f in sorted(base.glob(f'rank{rank}_*.jsonl'))
                for r in map(json.loads,f.read_text().splitlines()) if r['step'] >= 1901]
        assert len(rows)==100 and {r['step'] for r in rows}==set(range(1901,2001))
        all_rows.extend(rows)
    state=torch.load(base/'checkpoint_2000.pt',map_location='cpu',weights_only=True)
    def stat(key):
        samples=[r[key] for r in all_rows]
        return list(map(float,np.percentile(samples,[0,50,100])))
    write_json('v0_2000_forensics.json',dict(cases=reports,
        missing=['EEF/object full rotation', 'absolute object center XYZ per control', 'physical finger qpos',
                 'per-physics-tick contact chronology', 'pre-adapter normalized grip'],
        contact_sampling='25 physics substeps at 500 Hz per control; stored boolean OR/force peak per 20 Hz control',
        parent_checkpoint=dict(step=state['step'], keys=sorted(state),
          optimizer_present=bool(state.get('optimizer',{}).get('state')),scheduler_present='scheduler' in state,
          old_initial_lr=read(base/'protocol.json')['lr'],first_logged_lr=all_rows[0]['options'],
          final_optimizer_lr=[x['lr'] for x in state['optimizer']['param_groups']],
          injector_grad_min_median_max=stat('injector_grad'),lora_grad_min_median_max=stat('lora_grad'),
          total_grad_min_median_max=stat('total_grad'))),out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    audit(args.base,args.out)
