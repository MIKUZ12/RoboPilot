"""Archive rejected Train tracks with explicit undefined camera projections."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import numpy as np

import build_wan_robomaster_canonical as canonical
from idm_book_data import write_json
from pilot_wan_robomaster_rebuild import stages
from vta_tracks_data import Tracks
from vta_cf_ablation_data import verify_split


def projection(xyz,calibration):
    pos,axes,focal=calibration
    local=(xyz-pos)@axes
    defined=local[...,2]>0
    xy=np.full((*defined.shape,2),np.nan,dtype=local.dtype)
    xy[defined]=63.5+focal*local[defined,:2]/local[defined,2,None]
    return xy,defined


def pack(rows, geom):
    arm,obj,masks,touch,held=map(np.asarray,zip(*rows,strict=True))
    arm_uv,arm_valid=projection(arm,geom.calibration)
    obj_uv,obj_valid=projection(obj,geom.calibration)
    # capture() insists on finite training tensors. Preserve the true validity
    # independently, and restore the undefined coordinates before archival.
    return dict(arm_xyz=arm,objects=obj,mask_bits=masks,touched=touch,held=held,
                phase=stages(touch,held,obj),arm_uv=np.nan_to_num(arm_uv,nan=0.),arm_uv_defined=arm_valid,
                obj_uv=np.nan_to_num(obj_uv,nan=0.),obj_uv_defined=obj_valid,names=np.asarray(geom.names,dtype='S'))


def run(job):
    root,raw,data,context,old,branches=job
    env=canonical.scene(raw)
    try:
        boundary,=canonical.read_member(data,context,('simulator_state',))
        fork=canonical.Fork(env,boundary)
        items=[]
        for branch in branches:
            ep=branch['sample_id']
            controls,=canonical.read_member(data,branch,('future_actions',))
            with patch.object(canonical,'pack_geometry',pack):
                episode=canonical.capture(fork,controls)
            checks=canonical.verify_render(env,fork.geom,episode)
            arm=episode['arm_uv_defined']; obj=episode['obj_uv_defined']
            episode['arm_uv'][~arm]=np.nan
            episode['obj_uv'][~obj]=np.nan
            assert len(arm)==129 and len(controls)==128
            row=dict(task=branch['task_id'],episode=ep,context=context,branch=branch,original_fork_hash=old,
                     fork_hash=fork.hash,hash_matches_accepted_dataset=old==fork.hash,known_projection_failure=not (arm.all() and obj.all()),
                     first_undefined_arm=next(iter(np.flatnonzero(~arm).tolist()),None),
                     first_undefined_object=next(iter(np.flatnonzero(~obj.all(1)).tolist()),None),
                     undefined_arm_frames=int((~arm).sum()),undefined_object_frames=int((~obj.all(1)).sum()),
                     rerender_exact_frames=checks,training_eligible=False)
            dst=root/f'cf_{ep}.h5'
            checksum=canonical.save_h5(dst,episode,row)
            items.append(dict(**row,path=str(dst),sha256=checksum))
        return items
    finally:
        env.close()


def main(root,workers):
    manifest=json.loads((root/'train_manifest.json').read_text())
    out=root/'unindexed_projection_failures'
    out.mkdir(exist_ok=False)
    db=Tracks();verify_split(db)
    jobs=[]
    try:
        for f in manifest['forks']:
            if not f['faults']:
                continue
            context=f['context']; task=context['task_id']
            ids=[x['episode'] for x in f['faults']]
            assert set(ids)<=set(db.splits['train']['samples'])
            jobs.append((out,db.paths[task],db.cf,context,f['fork_hash'],[db.samples[i] for i in ids]))
        records=[]
        with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn')) as pool:
            for r in pool.map(run,jobs):records.extend(r)
        assert len(records)==manifest['summary']['failed_cf_branches']
        write_json('manifest.json',dict(version=canonical.VERSION+'-unindexed-projection-failures',
            policy='Undefined projected coordinates remain NaN with explicit validity; excluded from the frozen training index.',
            records=records),out)
        print('archived',len(records),'projection failures',sum(x['known_projection_failure'] for x in records),flush=True)
    finally:
        db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    main(a.root.resolve(),a.workers)
