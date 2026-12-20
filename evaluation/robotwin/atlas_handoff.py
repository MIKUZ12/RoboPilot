"""Build portable, script-only RoboTwin scorecards with locally embedded real replays."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from rt37_jitter_eval.evidence import jaw
from score_handoff import digest, read_rows

PREFIX = 'RoboPilot_V37_RoboTwin_Terra'
TEMPLATE = Path(__file__).with_name('handoff.html.in')

labels="""扶正并拿起瓶子|用锤敲积木|按颜色排列积木|按大小排列积木|按闹钟|按铃|倾倒小桶|双臂拿滚筒|交接积木|交接麦克风|挂马克杯|双臂提锅|移动罐子到锅边|把药瓶放在垫上|移开扑克牌|把订书机放在垫上|打开笔记本电脑|开微波炉|抓取不同瓶子|双臂拿瓶子|放在目标左边|放在目标右边|把面包放进篮中|把面包放进锅中|摆放汉堡和薯条|装罐并提篮|把罐子放进塑料盒|把容器放到盘中|摆放一双鞋|放置空杯|摆放风扇|把鼠标放在垫上|把物体放进篮中|把物体放到秤上|把物体放上支架|把手机放上支架|放置鞋子|按订书机|把瓶子扔进垃圾桶|打开抽屉放入物体|转动二维码|扫描物体|摇瓶子|水平摇瓶子|叠三块积木|叠两块积木|叠三个碗|叠两个碗|盖章|拨动开关"""

def select(rows, per_mode=8):
    # Fixed, deterministic display rule, independent of the denominator.
    chosen = []
    for mode in ('c2c', 'c2r'):
        local = [x for x in rows if x['stage'] == mode]
        order = sorted(local, key=lambda e: hashlib.sha256(e['case'].encode()).hexdigest())
        predicates = (
            lambda e: e['direct_chunks'] and e['success'] and not e['old_success'],
            lambda e: e['direct_chunks'] and not e['success'] and e['old_success'],
            lambda e: e['returns'] and e['success'],
            lambda e: e['returns'] and not e['success'],
            lambda e: not e['direct_chunks'] and e['success'],
            lambda e: not e['direct_chunks'] and not e['success'],
            lambda e: e['direct_chunks'] and e['old_success'] and e['success'],
            lambda e: e['direct_chunks'] and not e['old_success'] and not e['success'],
        )
        selected = []
        for predicate in (*predicates, *([lambda e: True] * per_mode)):
            if len(selected) == per_mode:
                break
            pool = [x for x in order if x['case'] not in selected and predicate(x)]
            unseen = [x for x in pool if x['task'] not in {k.split('/')[1] for k in selected}]
            if pool:
                selected.append((unseen or pool)[0]['case'])
        chosen.extend(selected)
    return chosen


def load_rows(folder):
    numeric = ('success old_success steps step_limit seed chunks direct_chunks direct_steps handovers '
               'returns old_steps request_retries wrist_flags').split()
    strings = 'case task stage reason old_reason last_route instruction'.split()
    rows = []
    for row in read_rows(folder / 'episodes.csv'):
        obj = {k: int(row[k]) for k in numeric}
        obj.update({k: row[k] for k in strings})
        obj['idx'] = len(rows)
        rows.append(obj)
    assert len(rows) == 500 and len({e['case'] for e in rows}) == 500
    blocks = defaultdict(list)
    for line in read_rows(folder / 'decisions.csv'):
        blocks[line['case']].append([
            line['route'], int(line['first_step']), int(line['last_step']), line['subtask'],
            line['route_reason'], float(line['left_net_mm']), float(line['right_net_mm']),
            float(line['left_error_mm']), float(line['right_error_mm']), int(line['waypoints'])
        ])
    for row in rows:
        row['blocks'] = blocks[row['case']]
        assert len(row['blocks']) == row['chunks']
    return rows


def trace(root, k):
    with np.load(root / 'episodes' / k / 'trace.npz', allow_pickle=False) as z:
        tcp = z['world_tcp']
        cmd = np.concatenate((tcp[:1], jaw(z['command'])))
        # Keep one record per compressed video frame, plus every block edge and the real endpoint.
        ids = sorted(set(range(0, len(tcp), 2)) | {len(tcp) - 1})
        return np.column_stack((ids, np.rint(np.column_stack((
            tcp[ids].reshape(-1, 6), cmd[ids].reshape(-1, 6))) * 1000))).astype(int).tolist()


def output(path, summary, rows, chosen, titles, root, previews, verified, style, refs):
    records = []
    videos = []
    selected = set(chosen)
    for row in rows:
        r = dict(row)
        key = r['case']
        if key in selected:
            r['trace'] = trace(root, key)
            for group in (('now', 'ref') if refs else ('now',)):
                clip = previews / group / key / 'view.mp4'
                expected = verified[group, key]
                assert clip.stat().st_size == expected['bytes'] and digest(clip) == expected['clip_sha256']
                tag = group + str(row['idx'])
                videos.append((tag, clip))
                r[group] = tag
        records.append(r)
    assert len(selected) == len(chosen) and len(videos) == len(chosen) * (2 if refs else 1)
    portable = dict(stats=summary['per_mode'], total=summary['n'], titles=titles, records=records,
                    edition=style, selected=chosen, ref=refs, timing=summary.get('timing'))
    data = json.dumps(portable, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    data = data.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    first, last = TEMPLATE.read_text().split('<!--EMBEDDED-->')
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix('.writing')
    with draft.open('wb') as out:
        out.write(first.replace('%%DATA%%', data).encode('utf-8'))
        for tag, movie in videos:
            out.write(f'<script class="mp4" id="{tag}" type="application/octet-stream">'.encode('utf-8'))
            out.write(base64.b64encode(movie.read_bytes()))
            out.write(b'</script>\n')
        out.write(last.encode('utf-8'))
    draft.replace(path)
    return dict(name=('tasks/' if style == 'task' else '') + path.name, clips=len(videos),
                episodes=len(records), sha256=digest(path), bytes=path.stat().st_size)


def run(folder, root, cache, variant):
    stats = json.loads((folder / 'summary.json').read_text())
    verified = {(r['group'], r['case']): r for r in json.loads((folder / 'media.json').read_text())}
    stats['timing'] = json.loads((folder / 'switch_summary.json').read_text())
    for mode in ('c2c','c2r'):
        a, b = stats['per_mode'][mode], stats['timing'][mode]
        assert a['n'] == b['episodes']['all']['n'] == 250
        assert a['took_over'] == b['episodes']['all']['direct']
        assert a['chunks'] == b['runtime']['decisions']
        for kind in ('gained','lost','both','neither'):
            assert a[kind] == b['episodes'][kind]['n']
    rows = load_rows(folder)
    tasks = sorted({r['task'] for r in rows})
    names = dict(zip(tasks, labels.split('|'), strict=True))
    assert names['place_object_stand'] == '把物体放上支架' and names['click_bell'] == '按铃'
    chosen = select(rows)

    def make(file, subset, keys, style, ref):
        return output(folder / file, stats, subset, keys, names, root, cache, verified, style, ref)

    if variant == 'sample':
        return make('Sample.html', rows, select(rows, 2), 'sample', True)

    items = [make('index.html', rows, chosen, 'summary', True)]
    if variant == 'summary':
        print(items)
        return
    items.append(make(PREFIX + '_Full.html', rows, [r['case'] for r in rows], 'full', False))

    def task(t):
        sub = [r for r in rows if r['task'] == t]
        return make('tasks/' + t + '.html', sub, [r['case'] for r in sub], 'task', True)
    with ThreadPoolExecutor(8) as pool:
        items.extend(pool.map(task, tasks))
    assert len(items) == 52 and sum(it['clips'] for it in items) == 1532
    (folder / 'html.json').write_text(json.dumps(items, indent=2) + '\n')
    print('PORTABLE', len(items), 'reports,', sum(it['bytes'] for it in items), 'bytes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder', 'root', 'cache'):
        p.add_argument('--' + arg, required=True, type=Path)
    p.add_argument('--variant', choices=['all', 'summary', 'sample'], default='all')
    a = p.parse_args()
    run(a.folder, a.root, a.cache, a.variant)
