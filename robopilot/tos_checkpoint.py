"""Save on node tmpfs and hand bounded blocks to the project ToS uploader."""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from .retention import MODEL

BLOCK = 16 << 20


def uri(out):
    return os.environ['RP_TOS_RUNS'].rstrip('/') + '/' + out.parent.name + '/train'


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    for i in range(120):
        try:
            tmp.write_bytes(data)
            tmp.replace(path)
            return
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            if exc.errno not in (errno.EDQUOT, errno.ENOSPC) or i == 119:
                raise
            time.sleep(1)


def publish(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    size = src.stat().st_size
    digest = hashlib.sha256()
    deadline = time.monotonic() + 2000
    with src.open('rb') as stream:
        for block in iter(lambda: stream.read(BLOCK), b''):
            digest.update(block)
        sha = digest.hexdigest()
        atomic(dest/'request', json.dumps(dict(size=size,sha256=sha)).encode())
        # Receiver can restart from any block. Keep just one outstanding per rank.
        while not (dest/'verified').exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f'No ToS confirmation for {dest}')
            want = dest/'want'
            if not want.exists() or (dest/'block').exists():
                time.sleep(.025)
                continue
            idx = int(want.read_text())
            if idx < 0:
                time.sleep(.25)
                continue
            stream.seek(idx * BLOCK)
            atomic(dest/'block', idx.to_bytes(8,'big') + stream.read(BLOCK))
        if (dest/'verified').read_text() != sha:
            raise IOError(f'ToS checksum mismatch {dest}')
        (dest/'block').unlink(missing_ok=True)


def save_tos(engine, root):
    import torch.distributed as dist
    rank = dist.get_rank()
    tag = f'step_{engine.global_steps:06d}'
    dest = root/tag
    temp = '/dev/shm' if shutil.disk_usage('/dev/shm').free > 75 * 2**30 else '/tmp'
    with tempfile.TemporaryDirectory(dir=temp, prefix='rp37-') as scratch:
        stage = Path(scratch)
        (stage/tag).mkdir()
        engine.save_checkpoint(scratch, tag=tag, client_state={'completed_updates': engine.global_steps},
                               save_latest=False)
        names = [f'bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt']
        if rank == 0:
            names.insert(0,MODEL)
            publish(stage/'zero_to_fp32.py', root/'zero_to_fp32.py')
        for name in names:
            publish(stage/tag/name, dest/name)
            print('ToS verified', tag, name, flush=True)
        dist.barrier()
        if rank == 0:
            (stage/'latest').write_text(tag)
            publish(stage/'latest', dest/'latest')
        dist.barrier()
    return tag
