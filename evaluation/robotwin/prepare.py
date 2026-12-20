"""Prepare a clean, immutable RoboTwin test split and verify all public artifacts."""
import argparse, ast, hashlib, json, os, shutil
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'protocol'
ROOT=HERE.parents[1]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def record(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def read(path):return json.loads(path.read_text())
def rules(robotwin,task_names):
    result={}
    for task in sorted(task_names):
        source=(robotwin/'envs'/f'{task}.py').read_text()
        matches=[i for i in ast.walk(ast.parse(source)) if isinstance(i,ast.FunctionDef) and i.name=='check_success']
        assert len(matches)==1,task
        result[task]=ast.get_source_segment(source,matches[0])
    return result
def build(target,rt,resources,weights,foundation,verify_only=False):
    spec=read(SOURCE/'protocol.json')
    cases=read(SOURCE/'cases.json')
    checkpoint=read(ROOT/'training/records/weights.json')['robotwin_10ep']
    assert sha(SOURCE/'cases.json')==spec['cases']
    assert spec['checkpoint']==checkpoint['sha256']
    assert len({x['case'] for x in cases})==len(cases)==500
    names={x['task'] for x in cases}
    assert len(names)==50 and Counter((x['task'],x['mode'])for x in cases)=={(t,m):5 for t in names for m in ('c2c','c2r')}
    recipe=rules(rt/'RoboTwin',names)
    assert hashlib.sha256((json.dumps(recipe,indent=2,ensure_ascii=False)+'\n').encode()).hexdigest()==spec['static_checker']
    if not verify_only:
        file=weights/'robopilot.safetensors'
        assert file.stat().st_size==checkpoint['size'] and sha(file)==checkpoint['sha256']
        assert int((weights/'complete').read_text())==checkpoint['step']
        run=read(weights/'run.json')
        original=read(ROOT/'training/records/robotwin_10ep.json')['config']
        observed=dict(run['config'],foundation=original['foundation'])
        assert observed==original
        if foundation:
            assert (foundation/'checkpoint_step_154000.safetensors').is_file()
            run['config']['foundation']=str(foundation.resolve())
        else:
            assert Path(run['config']['foundation']).is_absolute()
        assert (resources/'runtime/a800/src/curobo').is_dir()
        for f in ('sim-env/bin/python','graphics/gl-libraries','graphics/libvulkan.so.1','RoboTwin/assets'):
            assert (rt/f).exists(),f
        for f in ('objects','verified.json','background_texture/complete.json','fonts/DejaVuSans.ttf','fonts/DejaVuSans-Bold.ttf'):
            assert (resources/'assets'/f).exists(),f
        for f in ('robopilot_rt37_shared/manifests/robotwin_demo_clean_openwam_legacy_stats.npy','sam2/model.safetensors'):
            assert (ROOT/f).is_file(),f
    target.mkdir(mode=0o700,parents=True,exist_ok=False)
    for sub in ('audit','episodes','leases','receipts','stations','queue','reports','logs','host','cache/train'):
        (target/sub).mkdir(mode=0o700,parents=True)
    shutil.copytree(SOURCE,target/'protocol')
    record(target/'protocol/weights.json',checkpoint)
    record(target/'protocol/train_plan.json',dict(updates=checkpoint['step']))
    record(target/'protocol/rules.json',recipe)
    (target/'host/live_limit').write_text('23\n')
    if not verify_only:
        for name in ('runtime','assets'):(target/name).symlink_to((resources/name).resolve(),target_is_directory=True)
        tr=target/'cache/train'
        (tr/'robopilot.safetensors').symlink_to(file.resolve())
        shutil.copyfile(weights/'complete',tr/'complete')
        record(tr/'run.json',run)
    print(f'Validated {len(cases)} cases and {len(names)} static checkers')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify-only',action='store_true',help='Make a separate CPU fixture. Produces no scores.')
    args=cli.parse_args()
    env=lambda k:Path(os.environ[k]).resolve()
    optional=lambda k:env(k) if os.getenv(k) else None
    build(env('ZR'),env('RT_INSTALL'),optional('RP_SUPPORT'),optional('RP_TRAIN'),optional('RP_FOUNDATION'),args.verify_only)
