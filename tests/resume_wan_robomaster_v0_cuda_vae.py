"""Restart the four-card V0 job from its latest complete optimizer state."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time

from handoff_wan_robomaster_v0_mlp import checkpoint, local_command
from idm_book_data import write_json
from wan_robomaster_v0_data import read


def resume(out, pid):
    bench = read(out / 'vae_cuda_benchmark.json')
    assert bench['shape'] == [8, 48, 5, 8, 16]
    assert bench['dtype'] == 'torch.bfloat16'
    assert bench['cosine'] > .999 and bench['relative_l2'] < .02
    assert bench['gpu_s'] < bench['cpu_s']
    handoff = read(out / 'local_4h20_handoff.json')
    cards = handoff['physical_gpu_ids']
    assert len(cards) == 4 and handoff['new_global_batch'] == 32
    receipt = out / 'cuda_vae_handoff.json'
    assert not receipt.exists()
    command = local_command(pid)
    assert b'torch.distributed.run' in command and str(out).encode() in command and b'train' in command
    number, path = checkpoint(out)
    last_logged = max(
        json.loads(line)['step'] for file in out.glob('rank0_*.jsonl')
        for line in file.read_text().splitlines() if line.endswith('}')
    )
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 90
    while local_command(pid):
        if time.monotonic() >= deadline:
            raise RuntimeError('The original torchrun is still running. No new job was started.')
        time.sleep(1)
    committed, selected = checkpoint(out)
    assert committed >= number
    if committed == number:
        assert selected == path
    archive = out / 'migration' / f'before_cuda_vae_step_{committed:04d}.pt'
    os.link(selected, archive)
    write_json(receipt.name, dict(
        utc=datetime.now(timezone.utc).isoformat(), previous_pid=pid,
        resume_step=committed, checkpoint=str(archive),
        last_logged_step_at_stop=last_logged, rolled_back_logged_updates=max(0, last_logged - committed),
        physical_gpu_ids=cards, per_device_batch=8, global_batch=32,
        training_vae_old_device='cpu', training_vae_new_device='cuda',
        benchmark=str(out / 'vae_cuda_benchmark.json'),
    ), out)
    print(f'CUDA VAE restart from committed update {committed}; previous log reached {last_logged}', flush=True)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(map(str, cards))}
    os.execvpe('bash', ['bash', 'tests/run_wan_robomaster_v0_local4.sh', str(out)], env)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('torchrun_pid', type=int)
    args = parser.parse_args()
    resume(args.out.resolve(), args.torchrun_pid)
