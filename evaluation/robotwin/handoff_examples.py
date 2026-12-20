"""Make the single-file synchronized player for three illustrative paired runs."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from media_handoff import transcode
from rt37_jitter_eval.evidence import jaw

FILE = 'RoboTwin_Handoff_Examples.html'
EXAMPLES = [
    ('c2c/place_container_plate/seed-100000', 65, '抓碗时重新张爪',
     '右手正在闭合。Terra 判断没夹住碗，立刻要求张爪并向左挪。上轮继续执行，碗随后随手抬起，本轮碗留在桌面。单看头部相机，这一刻很难确认接触。'),
    ('c2c/place_a2b_right/seed-100000', 33, '切换手臂并大幅转腕',
     'Terra 看到右手几乎没动，直接要求右手移动约 34 厘米并旋转 90°。上轮左手移动了小车，终态满足肥皂在小车右侧的相对位置和双爪打开条件。官方判分没有要求小车保持原位。'),
    ('c2r/press_stapler/seed-100002', 33, '右手转向订书机',
     '任务指令指定右臂。上轮左手靠近旁边的物体，碰倒了绿瓶。本轮第一块后由 Terra 接管右手，连续两块完成定位与下压，触发原生接触判定。'),
]


def make(root, previous, cache, dest):
    scenes, clips = [], []
    for i, (case, step, name, caption) in enumerate(EXAMPLES):
        paths = [base / 'episodes' / case for base in (previous, root)]
        old, new = [json.loads((p / 'episode.json').read_text()) for p in paths]
        assert old['instruction'] == new['instruction'] and old['checkpoint'] == new['checkpoint']
        assert old['success'] != new['success'] and new['step_limit'] == old['step_limit']
        active = next(ch for ch in new['chunks'] if ch['route'] == 'KEYPOSE')
        start, end = active['start'], active['end']
        assert step == start + 1 and end == start + 32
        with np.load(paths[0] / 'trace.npz') as before, np.load(paths[1] / 'trace.npz') as now:
            points, cmd = now['world_tcp'], jaw(now['command'])
            deviation = np.linalg.norm((points[:step] - before['world_tcp'][:step]), axis=-1).max()
            final_error = np.linalg.norm(cmd[end-1, 1] - points[end, 1])
            reach = np.linalg.norm(cmd[start:end, 1] - points[start, 1], axis=-1).max()
            opening = now['state'][[start, end], 15].clip(0, 1)
        rec = dict(case=case, name=name, caption=caption, step=step, end=end,
                   instruction=new['instruction'], reason=active['guide']['route_reason'],
                   stats=[f'{deviation*1000:.1f} mm', f'{reach*1000:.1f} mm',
                          f'{final_error*1000:.1f} mm', f'{opening[0]:.2f} → {opening[1]:.2f}'],
                   episodes=[])
        for tag, base, ep in (('ref', previous, old), ('now', root, new)):
            transcode(ep, base, cache, tag)
            video = (cache / tag / case / 'view.mp4').read_bytes()
            clips.append(f'<script type="application/octet-stream" id="{tag}{i}">' +
                         base64.b64encode(video).decode() + '</script>')
            assert ep['success'] or ep['termination'] == 'TIMEOUT'
            rec['episodes'].append(dict(id=tag+str(i), success=int(ep['success']), steps=ep['steps']))
        scenes.append(rec)
    html = Path(__file__).with_name('examples.html.in').read_text()
    data = json.dumps(scenes, ensure_ascii=False).replace('<', r'\u003c')
    dest.mkdir(exist_ok=True, parents=True)
    result = dest / FILE
    result.write_text(html.replace('%%DATA%%', data).replace('%%FILMS%%', '\n'.join(clips)))
    print(result.name, result.stat().st_size, 'bytes /', len(clips), 'embedded movies')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'previous', 'cache', 'dest'):
        p.add_argument('--'+key, required=True, type=Path)
    make(**vars(p.parse_args()))
