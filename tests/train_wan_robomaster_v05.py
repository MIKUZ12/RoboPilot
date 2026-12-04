"""Post-train V0 for 2,000 updates on Train only using region-weighted video FM."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import h5py
import numpy as np
import torch
import torch.distributed as dist

from idm_book_data import write_json
from pilot_wan_robomaster_rebuild import target_window
import train_wan_robomaster_v0_fm as v0
from wan_robomaster_v0_data import mirror, read, sha

STEPS = 2000
SAVES = (500, 1000, 1500, 2000)
LR = (3e-5, 1e-5)
SEED = 7331
EVENTS = ('grasp', 'release', 'pre_grasp')


def classify(row):
    """Index mutually exclusive Train windows by action and physical events."""
    with h5py.File(mirror(row['path']), 'r') as file:
        actions = file['actions'][:, 6]
        fingers = np.abs(file['proprio'][:, -2:]).sum(axis=1)
        held = file['held'][:].any(1)
        touched = file['touched'][:].any(1)
    close = actions > .5
    opened = actions < -.5
    close_edges = np.flatnonzero(~close[:-2] & close[1:-1] & close[2:]) + 2
    open_edges = np.flatnonzero(~opened[:-2] & opened[1:-1] & opened[2:]) + 2
    after = lambda t: min(t + 4, len(fingers) - 1)
    grasp = [t for t in close_edges if fingers[t - 1] - fingers[after(t)] >= .002]
    grasp.extend((np.flatnonzero(~held[:-1] & held[1:]) + 1).tolist())
    grasp.extend(t for t in np.flatnonzero(~touched[:-1] & touched[1:]) + 1
                 if t >= 1 and close[t - 1])
    release = [t for t in open_edges if fingers[after(t)] - fingers[t - 1] >= .002]
    release.extend(t for t in np.flatnonzero(held[:-1] & ~held[1:]) + 1 if opened[t - 1])
    anchors = np.asarray(row['windows'])[:, 0].astype(int)
    labels = np.full(anchors.shape, 'other', dtype='<U9')
    for event in grasp:
        labels[(anchors + 16 < event) & (anchors + 32 >= event)] = 'pre_grasp'
    for event in release:
        labels[(anchors < event) & (anchors + 16 >= event)] = 'release'
    for event in grasp:
        labels[(anchors < event) & (anchors + 16 >= event)] = 'grasp'
    return list(zip(anchors.tolist(), labels.tolist(), strict=True))


def prepare(out):
    rows = read(out / 'train_index.json')['records']
    assert Counter(r['source'] for r in rows) == {'cf': 3399, 'expert': 442}
    with ThreadPoolExecutor(max_workers=8) as executor:
        labels = list(executor.map(classify, rows))
    counts = Counter((r['source'], category) for r, windows in zip(rows, labels, strict=True)
                     for _, category in windows)
    tasks = Counter((r['source'], r['task'], category) for r, windows in zip(rows, labels, strict=True)
                    for category in set(label for _, label in windows))
    assert all(counts[source, event] for source in ('cf', 'expert') for event in (*EVENTS, 'other'))
    write_json('event_index.json', dict(rows=labels,
        counts=[[list(k), v] for k, v in sorted(counts.items())],
        episode_counts=[[list(k), v] for k, v in sorted(tasks.items())],
        semantics='post-control state t; sustained sign edge and 2 mm motion in combined finger width within four controls, or new grasp contact or confirmed open release; grasp > release > pre_grasp > other',
        pre_grasp='window end within 16 controls before Grasp anchor'),
        out)


class Sampler:
    def __init__(self, out):
        rows = read(out / 'train_index.json')['records']
        labels = read(out / 'event_index.json')['rows']
        self.pools = defaultdict(list)
        for row, windows in zip(rows, labels, strict=True):
            labels_by_time = dict(windows)
            grouped = defaultdict(list)
            for t, mm, third, phase in row['windows']:
                label = labels_by_time[t]
                item = (t, mm, third, phase, label)
                grouped[label].append(item)
                if label == 'other' and mm >= 30:
                    grouped['dynamic'].append(item)
                    if third in (1, 2):
                        grouped['mid_late_dynamic'].append(item)
            episode = {k: v for k, v in row.items() if k != 'windows'}
            for label, entries in grouped.items():
                self.pools[row['source'], label].append((episode, entries))
        assert all(self.pools[source, label] for source in ('cf', 'expert')
                   for label in (*EVENTS, 'other', 'dynamic', 'mid_late_dynamic'))

    def draw(self, step, rank):
        rng = np.random.default_rng([SEED, step, rank])
        entries = []
        for source, pools in (
            ('cf', (EVENTS[(step + rank) % 3], 'other', 'other', 'dynamic', 'mid_late_dynamic')),
            ('expert', (EVENTS[(step + rank + 1) % 3], 'other', 'mid_late_dynamic')),
        ):
            for pool in pools:
                episodes = self.pools[source, pool]
                row, windows = episodes[int(rng.integers(len(episodes)))]
                t, mm, third, phase, label = windows[int(rng.integers(len(windows)))]
                entries.append(dict(row=row, anchor=t, mm=mm, third=third, phase=phase,
                                    label=label, noise_seed=int(rng.integers(1, 2**31))))
        assert Counter(e['label'] == 'other' for e in entries) == {True: 6, False: 2}
        return entries


def region_weights(entry):
    """Build loss-only motion support from the synchronized Train segmentation."""
    row, t = entry['row'], entry['anchor']
    with h5py.File(mirror(row['path']), 'r') as file:
        names = [n.decode() for n in file['names'][:]]
        obj = target_window(file['phase'][:], t, names, row.get('object_name'))
        columns = [0, obj + 1] if obj >= 0 else [0]
        packed = file['mask_bits'][t:t + 17, columns]
    instances = np.unpackbits(packed, axis=-1, count=128).astype(bool)
    changes = np.any(instances[1:] != instances[:-1], axis=1)
    grouped = changes.reshape(4, 4, 128, 128).any(1)
    import cv2
    grown = np.stack([cv2.dilate(frame.astype(np.uint8), np.ones((7, 7), np.uint8))
                       for frame in grouped])
    external = grown.reshape(4, 8, 16, 8, 16).max(axis=(2, 4))
    weights = np.ones((1, 1, 5, 8, 16), dtype=np.float32)
    weights[0, 0, 1:, :, :8] += external
    weights[0, 0, 1:, :, 8:] = 1.5
    return weights


def weighted_loss(weights, *, flow_pred, targets, timesteps, scheduler, future_loss_mask):
    valid = future_loss_mask.float().expand(
        flow_pred.shape[0], 1, *flow_pred.shape[2:])
    raw = weights.detach().float().expand_as(valid)
    count = valid.sum(dim=(1, 2, 3, 4), keepdim=True)
    mean = (raw * valid).sum(dim=(1, 2, 3, 4), keepdim=True) / count.clamp_min(1.)
    normalized = raw * valid / mean.clamp_min(1e-6)
    timestep = scheduler.training_weight(timesteps.flatten()).reshape_as(timesteps)
    error = (flow_pred.float() - targets.detach().float()).square()
    return (error * normalized * timestep[:, None, :, None, None]).sum() / (
        count.sum().clamp_min(1.) * flow_pred.shape[1])


def smoke():
    g = torch.Generator().manual_seed(24)
    pred = torch.randn(1, 48, 5, 8, 16, generator=g, requires_grad=True)
    target = torch.randn(pred.shape, generator=g)
    sigma = torch.arange(5)[None]
    mask = torch.tensor([0, 1, 1, 1, 0]).reshape(1, 1, 5, 1, 1)

    class Scheduler:
        @staticmethod
        def training_weight(t):
            return 1. + t.float() / 3.

    args = dict(flow_pred=pred, targets=target, timesteps=sigma, scheduler=Scheduler(),
                future_loss_mask=mask)
    weights = torch.ones(1, 1, 5, 8, 16)
    original = v0.masked_video_flow_match_loss(**args)
    equal = weighted_loss(weights, **args)
    torch.testing.assert_close(equal, original, atol=1e-6, rtol=0)
    weights[..., :8] = 2.
    weights[..., 0, :, :] = 1000.
    weights[..., -1, :, :] = 777.
    weighted = weighted_loss(weights, **args)
    weights[..., 0, :, :] = .1
    weights[..., -1, :, :] = .1
    assert weighted_loss(weights, **args) == weighted
    weighted.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[:, :, 1:4].abs().sum() > 0
    assert torch.count_nonzero(pred.grad[:, :, [0, 4]]) == 0
    return dict(unit_weights_native_abs=float((equal - original).detach().abs()),
                ignored_current_and_padding=True, finite_gradient=True)


def train(out, base):
    rank, world = int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    assert world in (2, 4) and (out / 'v0_2000_forensics.md').is_file()
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=18))
    try:
        fit = v0.Model(out, f'cuda:{rank}', gpu_training_vae=True)
        parent = base / 'checkpoint_2000.pt'
        assert fit.restore(parent, optimizer=False) == 2000 and len(fit.opt.state) == 0
        for group, lr in zip(fit.opt.param_groups, LR, strict=True):
            group['lr'] = lr
        sampler = Sampler(out)
        operational = out / 'resume.pt'
        snapshots = sorted(out.glob('checkpoint_*.pt'))
        candidates = ([operational] if operational.exists() else []) + snapshots
        start = 0
        if candidates:
            # Named snapshots replace operational state at the same save boundary.
            latest = operational if operational.exists() else snapshots[-1]
            start = fit.restore(latest, optimizer=True)
        if rank == 0 and not (out / 'protocol.json').exists():
            write_json('protocol.json', dict(phase='new post-training phase',
                initialized_model=str(parent), parent_sha256=sha(parent), inherited_optimizer=False,
                gpus=world, microbatch=8, accumulation=1, effective_global_batch=world * 8,
                cf_expert_per_device=[5, 3], max_steps=STEPS, checkpoint_steps=SAVES,
                sampling_seed=SEED, val_seed=173, cfg=1.0, producer_text=[''], consumer_text=None,
                lr=LR, cosine_floor=.1, optimizer='AdamW', weight_decay=.01, grad_clip=1.,
                event_per_source_per_card=1, objective='future video region-weighted FM only',
                motion_weights='2 external changed segmentation support (7px dilation), 1.5 entire wrist, 1 other; normalize each sample over valid future latent positions',
                validation='same sealed Val-v0-frozen, original evaluator, final snapshot',
                code={p.name:sha(p) for p in (Path(__file__),Path(v0.__file__),
                      Path(__file__).with_name('eval_wan_robomaster_v0_closed.py'))}),out)
        dist.barrier()
        filename = out / f'rank{rank}_{start:04d}_{time.time_ns()}.jsonl'
        with filename.open('x', buffering=1) as log:
            for step in range(start + 1, STEPS + 1):
                tick = time.monotonic()
                torch.cuda.reset_peak_memory_stats(rank)
                fit.opt.zero_grad(set_to_none=True)
                entries = sampler.draw(step, rank)
                _, batch = fit.load_batch(entries)
                weights = iter([torch.as_tensor(region_weights(e), device=fit.device) for e in entries])
                native_loss = v0.masked_video_flow_match_loss
                baseline_values = []

                def reduce(**kwargs):
                    weight = next(weights)
                    if step == 1 or step % 50 == 0:
                        with torch.no_grad():
                            baseline_values.append(native_loss(**kwargs))
                    return weighted_loss(weight, **kwargs)

                monitor = step == 1 or step % 50 == 0
                with patch.object(v0, 'masked_video_flow_match_loss', reduce), \
                     patch.object(dist, 'is_initialized', return_value=False):
                    loss, stats = fit.flow(batch, record=monitor, audit=step == 1)
                    loss.mean().backward()
                assert next(weights, None) is None
                if monitor:
                    assert stats['wrist_max'] == stats['untouched_max'] == 0.
                if any(p.grad is None for p in fit.params):
                    raise RuntimeError('Expected Injector/LoRA gradient is missing')
                sizes = [p.numel() for p in fit.params]
                flat = torch.cat([p.grad.reshape(-1) for p in fit.params])
                dist.all_reduce(flat)
                flat.div_(world)
                for p, grad in zip(fit.params, flat.split(sizes), strict=True):
                    p.grad = grad.view_as(p)
                injector_grad = float(v0.norm(fit.injector))
                lora_grad = float(v0.norm(fit.adapter))
                grad = float(torch.nn.utils.clip_grad_norm_(fit.params, 1., error_if_nonfinite=True))
                assert injector_grad > 0 and lora_grad > 0 and torch.isfinite(loss).all()
                factor = .1 + .9 * (1 + math.cos(math.pi * (step - 1) / (STEPS - 1))) / 2
                lr = [x * factor for x in LR]
                for group, rate in zip(fit.opt.param_groups, lr, strict=True):
                    group['lr'] = rate
                fit.opt.step()
                row = dict(step=step, workers=world, weighted_fm=float(loss.detach().mean()),
                    native_fm=float(torch.stack(baseline_values).mean()) if monitor else None,
                    injector_grad=injector_grad, lora_grad=lora_grad, grad=grad, lr=lr,
                    seconds=time.monotonic() - tick, peak_GiB=torch.cuda.max_memory_allocated(rank)/2**30,
                    layer_l2_and_hidden_ratio=torch.stack(stats['norms']).mean(1).cpu().tolist() if monitor else None,
                    examples=[dict(source=e['row']['source'], task=e['row']['task'], episode=e['row']['episode'],
                                   label=e['label'], t=e['anchor'], mm=e['mm'], third=e['third'],
                                   phase=e['phase']) for e in entries])
                log.write(json.dumps(row, allow_nan=False) + '\n')
                if step in SAVES or step % 100 == 0:
                    if rank == 0:
                        fit.save(out, step, resumable=step not in SAVES)
                        if step in SAVES:
                            operational.unlink(missing_ok=True)
                    dist.barrier()
    finally:
        dist.destroy_process_group()


def summary(out):
    config = read(out / 'protocol.json')
    streams = []
    for rank in range(config['gpus']):
        streams.append({r['step']:r for path in sorted(out.glob(f'rank{rank}_*.jsonl'))
                        for r in map(json.loads, path.read_text().splitlines())})
    assert all(len(s) == STEPS for s in streams)
    groups = [[s[step] for s in streams] for step in range(1, STEPS + 1)]
    native = np.asarray([np.mean([r['native_fm'] for r in g]) if g[0]['native_fm'] is not None
                         else np.nan for g in groups])
    weighted = np.asarray([np.mean([r['weighted_fm'] for r in g]) for g in groups])
    ema = []
    for value in weighted:
        ema.append(float(value if not ema else .98 * ema[-1] + .02 * value))
    steps = np.arange(1, STEPS + 1)
    np.savetxt(out / 'fm_curve.csv', np.column_stack((steps, weighted, ema, native)),
               delimiter=',',header='step,weighted_fm,ema,unweighted_fm_on_logged_steps',comments='')
    from matplotlib import pyplot as plt
    fig, axis = plt.subplots(figsize=(8, 3.8), layout='constrained')
    axis.plot(steps, weighted, alpha=.3, linewidth=.8, label='Weighted FM')
    axis.plot(steps, ema, linewidth=1.5, label='Weighted FM EMA')
    axis.plot(steps[np.isfinite(native)], native[np.isfinite(native)], linewidth=1, label='Unweighted FM probe')
    axis.set(xlabel='Post-training optimizer step', ylabel='Video FM')
    axis.legend(frameon=False)
    fig.savefig(out / 'fm_curve.png', dpi=160)
    plt.close(fig)
    counts, event_episodes, distinct = Counter(), defaultdict(set), defaultdict(set)
    for g in groups:
        for r in g:
            assert Counter(e['source'] for e in r['examples']) == {'cf':5, 'expert':3}
            for e in r['examples']:
                key = e['source'], e['label']
                counts[key] += 1
                event_episodes[key].add((e['task'],e['episode']))
                distinct[e['source']].add((e['task'],e['episode']))
    durations = [max(r['seconds'] for r in g) for g in groups]
    write_json('train_summary.json', dict(updates=STEPS,
        checkpoints={step:str(out/f'checkpoint_{step:04d}.pt') for step in SAVES},
        stage_exposure=[[list(k),n,len(event_episodes[k])] for k,n in sorted(counts.items())],
        distinct_seen={k:len(v) for k,v in distinct.items()},
        event_fraction=sum(n for (_,label),n in counts.items() if label!='other')/sum(counts.values()),
        max_peak_GiB=max(r['peak_GiB'] for g in groups for r in g), step_median_s=float(np.median(durations)),
        optimizer_wall_s=sum(durations),first_last_50_fm=[float(weighted[:50].mean()),float(weighted[-50:].mean())],
        native_first_last=[float(native[0]),float(native[-1])]),out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('mode', choices=('prepare', 'train', 'summary'))
    p.add_argument('--base', type=Path)
    a = p.parse_args()
    if a.mode == 'prepare':
        write_json('loss_preflight.json', smoke(), a.out)
        prepare(a.out)
    elif a.mode == 'train':
        train(a.out, a.base)
    else:
        summary(a.out)
