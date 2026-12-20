"""A bounded observable execution ledger. No task names, privileged state or current rewards."""
from lessons import fields,enum,sentence,digest,PROBLEMS,TACTICS,canonical
import json
VERSION='conditional-recovery-1'
GUIDE="""Use the current instruction and official conditions at each decision. Lessons are past observations or proposals; use a matching trigger only. Prioritize effects actually seen. Discard a contradicted lesson unless current evidence justifies adaptation. A previous result may come from a different scene. Never transplant layout coordinates. P is a technique to preserve and R is a possible repair; neither proves causality.
Read the PUBLIC FEEDBACK each time. Check the last expected object change in the latest view, including adjacent non-targets and work that was already correct. The measured response is from the PRECEDING executed block. mm lists maximum commanded excursion from its start, maximum actual excursion, and mean synchronized tracking error, in mm. Jaw positions and commands do not establish a grasp. No visual change plus a small command differs from a large tracked command that missed or moved a neighbor. Do not chase the end of a long guide at every chunk. Keep productive motion on a valid active plan. A lost reference or a changed scene needs issue and new coordinates.
For the check record, effect compares the last expectation to visible evidence. guard tests forbidden changes to non-targets, ordering, earlier work and any unresolved condition, not an unfinished final goal. Write condition as the concrete protected condition. A broken guard persists until you see it restored. fixed needs visible evidence for the SAME condition. unknown means inspect without assuming completion. Never leave a known collateral error unresolved to begin unrelated work. Distinguish an incomplete subgoal from an invariant violation. Choose start on the first block, continue for an unfinished correct motion, advance only after positive evidence AND a clear or fixed guard, inspect to disambiguate, repair to restore or change a failed strategy. active requires visible progress. state one next observable effect. These fields are brief visual facts and labels only. They are not WAM control inputs.
After an ineffective contact, modify the physical guide, not just the wording. If the active arm barely responds, check which arm/path/reference actually went to WAM and re-anchor to its measured fingertips. For well-tracked motion without effect, change the contact side or point, split approach from manipulation, or change arm if allowed. If the object slipped, reacquire before transport. If another object moved, inspect and restore it before resuming; protect completed work while doing so. When an occlusion prevents assessment, clear just enough to inspect. Do not loop the failed geometry. A good grasp needs visible co-motion before transport. Do not command a jaw or force directly. Use current legal plan fields only."""
def form(card):
    ids=[r['id'] for r in card.get('lessons',[])]
    return fields(effect=enum('initial','confirmed','active','miss','unknown'),
        guard=enum('clear','broken','unknown','fixed'),condition=sentence(84),
        fault=enum(*PROBLEMS),mode=enum('start','continue','advance','inspect','repair'),
        tactic=enum(*TACTICS),lesson=enum('none',*ids),expect=sentence(92))
def start():
    return dict(pending=None,last=None,recent_repairs=[],streak=0)
def feedback(state,movement):
    return dict(ledger=state,last_executed=movement)
def limits(state):
    return ('Previous failure unresolved. Try another geometry, inspect a different view or switch the allowed arm. '
            'Do not silently drop the pending condition.' if state['streak']>=2 else '')
def check(state,review):
    """Return a short request for the existing schema retry path; never synthesize robot movement."""
    e=review['effect'];g=review['guard'];mode=review['mode']
    if not all(review[k].strip() for k in ('condition','expect')):return 'Give a protected condition and one observable expected effect.'
    if state['last'] is None and (e!='initial' or mode!='start'):
        return 'First decision: select initial and start. Check the current scene before acting.'
    if state['last'] is not None and (e=='initial' or mode=='start'):
        return 'Check the last expectation. Use continue, inspect, repair, or advance, not start.'
    if mode=='advance' and (e!='confirmed' or g not in ('clear','fixed') or (state['pending'] and g!='fixed')):
        return 'Do not advance. Verify the last effect and the outstanding protected condition, or inspect/repair them first.'
    if g=='broken' and mode not in ('repair','inspect','start'):
        return 'Check the observed violation. Inspect it or plan a recovery, keeping the outstanding condition explicit.'
    if state['pending'] and g=='clear':
        return 'An outstanding condition remains. Report fixed only if visibly restored, otherwise broken or unknown. Keep working on it.'
    if e=='miss' and mode=='continue' and review['tactic']=='keep':
        return 'The last plan missed. Inspect or issue a changed corrective path instead of keeping the same failed plan.'
    return None
def reduce(state,decision,cue,idx):
    reason=check(state,decision)
    if reason:raise ValueError(reason)
    g=decision['guard'];p=state['pending']
    if g=='broken':
        if not p:p=dict(block=idx,condition=decision['condition'])
    elif g=='fixed':p=None
    failed=decision['effect']=='miss' or g=='broken'
    streak=state['streak']+1 if failed else 0
    recent=list(state['recent_repairs'])
    if decision['mode'] in ('repair','inspect'):
        recent.append(dict(block=idx,tactic=decision['tactic'],fault=decision['fault'],cue=cue[:100]))
    return dict(pending=p,last=dict(block=idx,expect=decision['expect'],mode=decision['mode'],tactic=decision['tactic']),
                recent_repairs=recent[-2:],streak=streak)
def motion(observed,requested,gripper,planned_grip,notes,active):
    """All quantities are in world meters until conversion. No threshold is used to force a decision."""
    import numpy as np
    a=np.asarray(observed,dtype=float);c=np.asarray(requested,dtype=float)
    grip=np.asarray(gripper,dtype=float);w=np.asarray(planned_grip,dtype=float)
    assert a.shape==(33,2,3) and c.shape==(32,2,3) and grip.shape==(33,2) and w.shape==(32,2)
    assert all(np.isfinite(v).all() for v in [a,c,grip,w])
    norm=lambda x:np.linalg.norm(x,axis=-1)*1000
    motion=np.stack((norm(c-a[0]).max(0),norm(a[1:]-a[0]).max(0),norm(c-a[1:]).mean(0)),axis=1)
    report={}
    for i,name in enumerate(('left','right')):
        report[name]=dict(mm=motion[i].round(1).tolist(),observed_open=grip[[0,-1],i].round(2).tolist(),
            command_open_range=np.array([w[:,i].min(),w[:,i].max()]).round(2).tolist(),active=active[name],fallback=notes.get(name))
    return report
def dojo_motion(history,command,last_input):
    import numpy as np
    obs=np.asarray(history,dtype=float).reshape(33,2,10)
    cmd=np.asarray(command,dtype=float).reshape(32,2,10)
    def pos(x):return x[...,[1,0,2]]*[-1,1,1]
    active={}
    for i,a in enumerate(('left','right')):
        seg=last_input['segments'][i]
        active[a]=[dict(kind=p['entity'],from_to=((np.asarray(p['path'])[[0,-1]]+.5)/[320,384]).round(3).tolist(),reference=p.get('reference') is not None)for p in seg['segments']]if seg else []
    return motion(pos(obs),pos(cmd),obs[:,:,9],cmd[:,:,9],last_input['fallbacks'],active)
def twin_motion(states,command,prev):
    import numpy as np
    from rt37_jitter_eval.evidence import jaw
    states=np.asarray(states,dtype=float).reshape(33,16)
    cmd=np.asarray(command,dtype=float).reshape(32,16)
    return motion(jaw(states),jaw(cmd),states[:,[7,15]],cmd[:,[7,15]],prev['fallbacks'],
            {a:[e['kind'] for e in prev['active'][a]['entities']]for a in ('left','right')})
