"""Validate recorded preflight artifacts before an operator submits the formal run."""
from pathlib import Path
import hashlib,json,sys
from wan_v2_spatial import sigma_nodes
import numpy as np

def validate(out):
    def read(name):return json.loads((out/name).read_text())
    for key in ['Val-v2-spatial','local44','tier1']:
        assert hashlib.sha256((out/(key+'.json')).read_bytes()).hexdigest()==(out/(key+'.sha256')).read_text().split()[0]
    cfg=read('candidate_config.json');steps=cfg['steps']
    plan=read('expected_sampler_counts.json')
    assert plan['batch_count']==steps and plan['shared_exposures']==steps*cfg['global_batch_per_loss']
    assert cfg['world']==8 and cfg['per_device']==8 and cfg['accumulation']==1 and cfg['global_batch_per_loss']==64
    assert steps in cfg['probe_steps'] and steps%cfg['checkpoint_period']==0
    assert set(cfg['evaluation'][str(steps)])=={'local','tier1','long'}
    fk=read('fk_audit.json');assert all(fk[s]['worst']['max_px']<1 for s in ('cf','expert'))
    comp=read('component_contracts.json');assert comp['branch_layers']==15 and len(comp['batch'])==8
    video=read('video_contract.json');assert video['video_fwd_count']==20 and len(video['kv_max_abs'])==30 and max(video['kv_max_abs'])==0
    np.testing.assert_allclose(video['sigma'],sigma_nodes()[1],rtol=0,atol=1e-12)
    assert len(read('video_source_mapping.json'))==831
    a=read('action_activation.json');assert len(a)==30 and all(x['finite'] for x in a)
    g=read('gradient_matrix.json');assert g['video_grad_max_abs']==g['action_grad_max_abs']==g['action_to_video_grads']==g['video_to_action_grads']==0
    assert g['unused_action']==g['unused_video']==[] and g['action_param_count']==video['new_action_parameters']
    for rank in range(2):
        rows=[json.loads(l) for l in (out/f'smoke_2_grad_r{rank}.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows]==[1,2,3] and all(r['device_batch']==8 and r['accumulation']==1 for r in rows)
    return dict(status='validated',planned_updates=steps,planned_shared_exposures=plan['shared_exposures'],active_action=g['action_param_count'],video_trainable=video['video_trainable'])

if __name__=='__main__':print(json.dumps(validate(Path(sys.argv[1]))))
