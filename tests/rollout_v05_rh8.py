"""Eight-step execution of the original V0.5 16-step video/action plan."""
from eval_wan_robomaster_v0_closed import (np, patch, hashlib, time, SimpleNamespace, writer, put, read, mirror, packed, physics, extract_libero_rollout_observation, Geometry, ValContact, camera, native, SEED, pad_position, state8, motion_at, first_latent, generate, project, safe_project, track, wrist_response, cosine, PlannerRequest, chart, write_json)

def rollout(out,model,case,index,env,start):
    folder=out/'val_step2000'/case['kind']/f"{case['task']}_{case['demo']}"/str(index)
    if (folder/'metrics.json').exists():return
    folder.mkdir(parents=True,exist_ok=True)
    files=[folder/'real_dual_view.mp4',folder/'generated_dual_view.mp4']
    streams=[writer(f) for f in files]
    config=case['routes'][index]
    with np.load(mirror(config['path']),allow_pickle=False) as rec:plan={k:rec[k] for k in rec.files}
    try:
        obs=start.restore(env)
        current=extract_libero_rollout_observation(obs)
        geom=Geometry(env);contacts=ValContact(env,book=case['task']==9)
        calibration=camera(env)
        condition_hash=hashlib.sha256(physics(env).tobytes()+packed(current).tobytes()).hexdigest()
        initial=packed(current)
        for stream in streams:put(stream,initial)
        with patch.object(native,'OUT',folder),patch.object(native,'SEED',SEED):
            planner,req=native.first_request(model.rt,model.comp,case['demo'],'empty',current,task_id=case['task'])
        actual=[pad_position(geom)];eef=[state8(obs)[:3]]
        targets=np.asarray([geom.trace._pose(k)[0] for k in geom.names])
        motion_onsets={};track_rows=[];blocks=[]
        rgb_generated=[];rgb_sim=[]
        started=time.monotonic()
        for j in range(0,case['horizon'],8):
            if contacts.rows and contacts.rows[-1]['success']:break
            signal,target_uv=motion_at(model,geom,plan,j,calibration)
            first=first_latent(model,current)
            result,generated,rec,hash_=generate(model,signal,first,planner,req)
            observations=[current];executed=[];world_video=[packed(current)]
            for row in result.steps[:min(8,case['horizon']-j)]:
                control=np.clip(row.raw_action,-1,1)
                obs,_=contacts.execute(control)
                current=extract_libero_rollout_observation(obs)
                observations.append(current);executed.append(control)
                actual.append(pad_position(geom));eef.append(state8(obs)[:3])
                rgb=packed(current);world_video.append(rgb);put(streams[0],rgb)
                for i,name in enumerate(geom.names):
                    if name not in motion_onsets and np.linalg.norm(geom.trace._pose(name)[0]-targets[i])>=.025:
                        motion_onsets[name]=j+len(executed)
                success=contacts.rows[-1]['success']
                planner.artifacts.executed(control,current,timestep=j+len(executed),terminal=success,success=success)
                if success:break
            for video_frame in generated[1:1+len(executed)]:put(streams[1],video_frame)
            world_video=np.asarray(world_video)
            t=len(executed);now=min(j,len(plan['pad'])-1);end=min(j+t,len(plan['pad'])-1)
            requested=project(plan['pad'][end],calibration)-project(plan['pad'][now],calibration)
            executed_uv=safe_project(np.asarray(actual[-1]),calibration)-safe_project(np.asarray(actual[j]),calibration)
            uv0=safe_project(np.asarray(actual[j]),calibration)
            # OSC's translation block is a world-coordinate position-goal
            # increment. Sum commanded increments only for direction checks.
            controller=env.robots[0].controller
            command_xyz=np.sum([controller.scale_action(u[:6])[:3] for u in executed],axis=0)
            command_uv=safe_project(np.asarray(actual[j])+command_xyz,calibration)-uv0
            vision=track(generated[:1+t,:,:128],uv0) if ((uv0>=4)&(uv0<=123)).all() else None
            wrist_fit=wrist_response(np.stack([generated,np.repeat(generated[:1],17,axis=0)]),
                      np.stack([world_video,np.repeat(world_video[:1],17,axis=0)])) if t==16 else []
            frame_blob=len(blocks)
            blocks.append(dict(t=j,actions=np.asarray(executed).tolist(),noise_sha256=hash_,seconds=[rec['VTA'],rec['A']],
                target_2d_delta_px=requested.tolist(),actual_2d_delta_px=executed_uv.tolist(),generated_track_2d_px=vision,
                commanded_goal_delta_sum_m=command_xyz.tolist(),commanded_goal_2d_proxy_px=command_uv.tolist(),
                actual_world_eef_delta_m=(eef[-1]-eef[j]).tolist(),planned_world_pad_delta_m=(plan['pad'][end]-plan['pad'][now]).tolist(),
                signed_actual_2d=cosine(executed_uv,requested) if np.linalg.norm(requested)>2 else None,
                signed_generated_2d=cosine(vision,requested) if vision is not None and np.linalg.norm(requested)>2 else None,
                wrist_vs_executed=wrist_fit))
            if t==8:
                rgb_generated.append(generated[:1+t]);rgb_sim.append(world_video);track_rows.append(j)
            req=PlannerRequest(result.session,tuple(observations),tuple(executed),j,j+t,True,'val',frame_blob+1)
        actual=np.asarray(actual);eef=np.asarray(eef)
        expert=plan['pad'][np.minimum(np.arange(len(actual)),len(plan['pad'])-1)]
        actual_2d=safe_project(actual,calibration);ideal_2d=safe_project(expert,calibration)
        error=np.linalg.norm(actual-expert,axis=1)
        px=np.linalg.norm(actual_2d-ideal_2d,axis=1)
        e_path=folder/'target_vs_executed.jpg';chart(e_path,initial[:,:128],ideal_2d,actual_2d)
        np.savez_compressed(folder/'trace.npz',target_xyz=expert,actual_xyz=actual,eef_xyz=eef,ideal_uv=ideal_2d,actual_uv=actual_2d,
                            video_at=np.asarray(track_rows),generated=np.asarray(rgb_generated),real=np.asarray(rgb_sim))
        facts=contacts.summarize()
        write_json('blocks.json',blocks,folder)
        write_json('contacts.json',contacts.rows,folder)
        carry=None
        if case['kind']=='path':
            lo,hi=case['carry_span'];section=slice(lo,min(hi+1,len(actual)))
            if lo<len(actual):carry=dict(frames=len(error[section]),mean_3d_cm=100*float(error[section].mean()),mean_2d_px=float(px[section].mean()))
        actual_order=list(motion_onsets)
        expected=case['expected_order'][index] if case['kind']=='order' else None
        result=dict(kind=case['kind'],task=case['task'],demo=case['demo'],route=index,steps=len(actual)-1,horizon=case['horizon'],
            checkpoint=2000,condition_sha256=config['sha256'],same_initial_fingerprint=condition_hash,seed=SEED,success=facts['success'],
            forensics=facts,order_onsets=motion_onsets,actual_order=actual_order,target_order=expected,
            order_correct=actual_order==expected if expected else None,mean_timed_arm_error_m=float(error.mean()),
            mean_timed_2d_error_px=float(px.mean()),carry_alignment=carry,stage='completed' if facts['success'] else facts['failure'],
            timings=dict(sec=time.monotonic()-started,median_predict_s=np.median([b['seconds'] for b in blocks],axis=0).tolist()),
            generated_video=str(files[1]),execution_video=str(files[0]),overlay=str(e_path),blocks=str(folder/'blocks.json'),track=str(folder/'trace.npz'))
        write_json('metrics.json',result,folder)
        print('VAL_CLOSED',case['kind'],case['task'],case['demo'],index,result['success'],result['steps'],flush=True)
    finally:
        for stream in streams:stream.release()



def evaluate(out,shard,nworkers):
    from pathlib import Path
    from diagnose_v05_rh8 import model_for,base,old,eight_request,oracle,ev
    from v05_oracle_trajectory_scheduler import RULES,PhysicalEvidence,Scheduler
    import sys
    assert (out/'rh8_smoke.json').exists()
    cases=ev.lockfile(base)
    model=model_for(out/'load'/str(shard))
    for k in range(shard,24,nworkers):
        c=cases[k//2];route=k%2
        plans=[oracle.read_plan(c,r) for r in (0,1)]
        plan=plans[route]
        scheduler=Scheduler(c,plan,plans[1-route] if c['kind']=='path' else None)
        env=ev.make_env({**c,'bddl':str(mirror(c['bddl']))})
        try:
            folder=out/'val_step2000'/c['kind']/f"{c['task']}_{c['demo']}"/str(route)
            def bind(*a,**kw):
                contact=PhysicalEvidence(*a,**kw);scheduler.attach(contact);return contact
            with patch.object(sys.modules[__name__],'ValContact',bind),patch.object(sys.modules[__name__],'motion_at',scheduler.condition),patch.object(native,'first_request',eight_request(native.first_request)),patch.dict(RULES,failed_grasp_blocks=6):
                rollout(out,model,c,route,env,ev.ClosedStart(env,c))
            m=read(folder/'metrics.json');prior=read(old/'val_step2000'/c['kind']/folder.parent.name/str(route)/'metrics.json')
            for key in ('same_initial_fingerprint','condition_sha256','seed','horizon'):assert m[key]==prior[key]
            s=scheduler.output()
            write_json('oracle_schedule.json',s,folder)
            ph=oracle.physical_metrics(scheduler.contacts.rows,plan,scheduler.segments,scheduler.contacts,ev.camera(env),s,m)
            write_json('scheduler_physics.json',ph,folder)
        finally:env.close()
if __name__=='__main__':
    from pathlib import Path
    import sys
    evaluate(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
