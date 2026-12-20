"""Check V3.7 window coverage before enabling cached batches."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from dataset37 import MAN
from .vae_cache import ROOT, RECORD_BYTES, SHAPE, BATCH

def report():
    eps=pd.read_parquet(MAN/'episodes.parquet',columns=['episode_uid','episode_length','task_name'])
    windows=pd.read_parquet(MAN/'windows.parquet',columns=['episode_uid','t'])
    groups=windows.groupby('episode_uid',sort=False).indices
    assert len(groups)==len(eps) and eps.episode_uid.is_unique
    missing=[]
    for row in eps.itertuples():
        n=row.episode_length-1
        ii=groups[row.episode_uid]
        assert np.array_equal(windows.t.values[ii],np.arange(n))
        shard=ROOT/(row.episode_uid+'.bf16')
        if not shard.is_file() or shard.stat().st_size!=n*RECORD_BYTES:
            missing.append(row.episode_uid)
    if missing:raise ValueError(f'{len(missing)} incomplete episodes: {missing[:5]}')
    summary=dict(episodes=len(eps),tasks=eps.task_name.nunique(),windows=len(windows),bytes=len(windows)*RECORD_BYTES,
                 record_shape=SHAPE,dtype='bfloat16',batch=BATCH,clip_offsets=list(range(0,33,4)),
                 checkpoint='OpenWAM_alpha/checkpoint_step_154000.safetensors',source='robopilot_v3_7_data/manifests/windows.parquet')
    out=ROOT/'coverage.json'
    out.with_suffix('.tmp').write_text(json.dumps(summary,indent=2))
    out.with_suffix('.tmp').replace(out)
    print(summary)

if __name__=='__main__':report()
