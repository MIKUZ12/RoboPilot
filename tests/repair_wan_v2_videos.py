"""Replay frozen Val cases and replace empty MP4s only after matching the original evidence."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from idm_book_policy import FrozenIDM
from wan_v2_assess import FROZEN, load_model, local, long


def read(path):
    return json.loads(path.read_text())


def run(out, step, mode, indices):
    runtime = load_model(out, step, torch.device('cuda'))
    idm = FrozenIDM() if mode == 'local' else None
    cases = read(FROZEN / 'manifest.json')['cases']
    entries = read(out / 'local44.json')
    pairs = read(out / 'Val-v2-spatial.json')['pairs']
    root = out / f'eval_{step}' / mode
    work = out / 'video_replays' / f'eval_{step}' / mode
    for i in indices:
        if mode == 'local':
            entry = entries[i]
            case = next(c for c in cases if (c['task'], c['demo']) == (entry['task'], entry['demo']))
            rel = Path(f'{i:02d}')
        else:
            case = cases[i // 2]
            pair = pairs[i // 2]
            assert all(case[k] == pair[k] for k in ('kind', 'task', 'demo', 'horizon'))
            rel = Path(case['kind']) / f"{case['task']}_{case['demo']}" / str(i % 2)
        source, replay = root / rel, work / rel
        while not (source / 'metrics.json').exists():
            time.sleep(30)
        empty = [f for f in source.glob('*.mp4') if f.stat().st_size == 258]
        if not empty:
            continue
        if mode == 'local':
            local(runtime, idm, case, entry, replay)
        else:
            long(runtime, case, pair['branches'][i % 2], replay)
        equal = {}
        for name in (['metrics.json', 'interventions.json'] if mode == 'local' else ['metrics.json']):
            original, rerun = read(source / name), read(replay / name)
            if mode == 'long':
                for record in [original, rerun]:
                    for key in ['model_seconds', 'elapsed_s']:
                        del record[key]
            equal[name] = original == rerun
        report = dict(evidence_matches=equal, replaced=[], replay=str(replay))
        if all(equal.values()):
            for f in empty:
                # Keep the original numerical results untouched. Newly written
                # clips have already passed frame-by-frame decode validation.
                if f.stat().st_size != 258:
                    raise RuntimeError(f'Video changed during replay: {f}')
                os.replace(replay / f.name, f)
                report['replaced'].append(f.name)
        (replay / 'video_repair.json').write_text(json.dumps(report, indent=2))
        print(rel, equal, len(report['replaced']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('step', type=int)
    parser.add_argument('mode', choices=['local', 'long'])
    parser.add_argument('indices', type=int, nargs='+')
    args = parser.parse_args()
    run(args.out, args.step, args.mode, args.indices)
