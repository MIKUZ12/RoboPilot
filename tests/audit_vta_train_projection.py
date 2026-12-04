"""Check camera-plane tracks against recorded Train RGB and matched simulation geometry."""
import json
import time

import cv2
import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from robosuite.utils.camera_utils import get_camera_segmentation, get_real_depth_map

from idm_book_data import Demo, RAW, ROOT
from idm_book_sim import ContactTrace, make_env, start_demo
from verify_cf_replay_offset import DATA, load_fields


OUT = ROOT / "experiments/openwam-vta-inventory"
SOURCE = ROOT / "experiments/idm-asymmetric-r1"
SIZE = 128


def camera(sim):
    k = sim.model.camera_name2id("agentview")
    r = sim.data.cam_xmat[k].reshape(3, 3)
    axes = r * [1, -1, -1]
    f = SIZE / 2 / np.tan(np.deg2rad(sim.model.cam_fovy[k]) / 2)
    return sim.data.cam_xpos[k].copy(), axes, f


def project(point, cam):
    p, axes, f = cam
    xyz = (np.asarray(point) - p) @ axes
    return (SIZE - 1) / 2 + f * xyz[..., :2] / xyz[..., 2:3]


def register(rgb, rendered, mask):
    # Integer translation measured on visible geometry, independent of the saved EEF label.
    y, x = np.nonzero(mask)
    valid = (x >= 7) & (y >= 7) & (x < SIZE-7) & (y < SIZE-7)
    y, x = y[valid], x[valid]
    if len(y) < 10:
        return None
    ref = rendered[y, x].astype(float)
    scores = [(float(np.abs(rgb[y+dy, x+dx]-ref).mean()), dx*dx+dy*dy, dx, dy)
              for dx in range(-7, 8) for dy in range(-7, 8)]
    err, _, dx, dy = min(scores)
    return dict(shift=[dx, dy], mae=err, pixels=len(x))


def lk(gray, initial):
    pts = initial.copy()
    out = [pts.copy()]
    for prev, current in zip(gray, gray[1:]):
        pts, status, _ = cv2.calcOpticalFlowPyrLK(prev, current, pts, None, winSize=(13,13), maxLevel=2)
        out.append(pts.copy())
    return np.concatenate(out, axis=1)


def benchmark_cuda_point(gray, seed, refs):
    """Single fixed 9x9 appearance template, normalized correlation, local 7px search."""
    import torch
    import torch.nn.functional as F
    with torch.inference_mode():
        stored=torch.from_numpy(np.stack(gray)).contiguous()
        seedxy=np.rint(seed).astype(int)
        def track():
            frames=stored.to("cuda",dtype=torch.float32)[:,None]/255.
            x,y=seedxy
            template=frames[:1,:,y-4:y+5,x-4:x+5].contiguous()
            centered=template-template.mean()
            mean=F.avg_pool2d(frames,9,1)
            norm=(81*(F.avg_pool2d(frames.square(),9,1)-mean.square()).clamp_min(1e-7)).sqrt()
            score=F.conv2d(frames,centered)/(norm*centered.norm().clamp_min(1e-7))
            # Score indices correspond to patch centers offset by (4,4).
            grid=torch.arange(-7,8,device=frames.device)
            dv,du=torch.meshgrid(grid,grid,indexing="ij")
            delta=torch.stack((du.flatten(),dv.flatten()),-1)
            pos=torch.tensor(seedxy,device=frames.device)
            out=[pos]
            for f in score[1:,0]:
                candidates=(pos+delta).clamp(4,SIZE-5)
                choice=f[candidates[:,1]-4,candidates[:,0]-4].argmax()
                pos=candidates.index_select(0,choice.reshape(1))[0]
                out.append(pos)
            return torch.stack(out).cpu().numpy()
        track()
        timings=[]
        for _ in range(3):
            torch.cuda.synchronize()
            start=time.perf_counter()
            coords=track()
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-start)
        return dict(device=torch.cuda.get_device_name(),seconds=timings,frames=len(gray),points=1,
                    input="decoded grayscale in host RAM; includes H2D, scoring, path and D2H",
                    vs_replay_px=[float(np.linalg.norm(coords[m["t"]]-m["object"])) for m in refs])


def audit(kind, demo=None, row=None, context=None):
    env = make_env()
    try:
        if kind == "expert":
            start_demo(env, demo)
            rgb = demo.images["agentview_rgb"][:, ::-1]
            state = demo.proprio
            count = len(demo.states)-1
            with h5py.File(RAW) as store:
                group = store[f"data/demo_{demo.number}"]
                schema = {k:list(group["obs"][k].shape) for k in group["obs"]}
            sample = demo.number
        else:
            rgb, state, actions = load_fields(row, ["observation.images.agentview_rgb", "observation.state", "future_actions"])
            boundary, = load_fields(context, ["simulator_state"])
            gripper = env.robots[0].gripper
            gripper.current_action = np.zeros(gripper.dof)
            obs = env.set_init_state(boundary)
            count = len(rgb)
            sample = row["sample_id"]
            schema = dict(proprio=list(state.shape), actions=list(actions.shape), rgb=list(rgb.shape),
                          boundary_sim_state=list(boundary.shape), context=context["context_id"], parent=context["parent_id"])
        trace = ContactTrace(env)
        sim = env.sim
        cam = camera(sim)
        names = np.array(trace.body_names)
        handids = np.flatnonzero(np.char.startswith(names, "gripper0"))
        bookids = np.flatnonzero(np.char.startswith(names, "black_book_1"))
        ids = np.unique(np.linspace(0,count-1,13).round().astype(int))
        shots, measurements, object_path = [], [], []
        for j in range(count):
            if kind == "expert":
                obs = env.set_init_state(demo.states[j+1])
            elif j:
                obs, *_ = env.step(actions[j-1].copy())
            if j not in ids:
                object_path.append(project(trace.data.xpos[body]+rotation()@local,cam))
                continue
            ref, z = sim.render(camera_name="agentview", height=SIZE, width=SIZE, depth=True)
            ref, z = ref[::-1], get_real_depth_map(sim, z[::-1])
            seg = get_camera_segmentation(sim,"agentview",SIZE,SIZE)
            geom = seg[...,0] == int(mujoco.mjtObj.mjOBJ_GEOM)
            hand, book = [geom & np.isin(seg[...,1], sub) for sub in (handids, bookids)]
            if j == 0:
                by,bx = np.nonzero(book)
                idx = np.argmin((bx-bx.mean())**2+(by-by.mean())**2)
                x,y = bx[idx],by[idx]
                origin,axes,f = cam
                w = origin + z[y,x]*(axes @ np.array([(x-63.5)/f,(y-63.5)/f,1.]))
                body = trace.book_id
                rotation = lambda: trace.data.xmat[body].reshape(3,3)
                local = rotation().T @ (w-trace.data.xpos[body])
            material = trace.data.xpos[body]+rotation()@local
            obj = project(material,cam)
            object_path.append(obj)
            ox,oy=np.rint(obj).astype(int)
            axial_depth = (material-cam[0])@cam[1][:,2]
            visible = bool(0<=ox<SIZE and 0<=oy<SIZE and book[oy,ox] and abs(z[oy,ox]-axial_depth)<.01)
            ee = project(state[j,:3],cam)
            replay = project(obs["robot0_eef_pos"],cam)
            pad = project(np.mean([trace.data.geom_xpos[k] for k in trace.pad_side],axis=0),cam)
            hand_reg, book_reg = register(rgb[j],ref,hand),register(rgb[j],ref,book)
            m=dict(t=int(j),ee=ee.tolist(),pad=pad.tolist(),object=obj.tolist(),object_visible=visible,hand_reg=hand_reg,book_reg=book_reg,
                   ee_vs_replay_px=float(np.linalg.norm(ee-replay)),saved_vs_render_rgb_mae=float(np.abs(rgb[j].astype(float)-ref).mean()))
            if hand_reg:
                m["ee_vs_rgb_registered_px"]=float(np.linalg.norm(ee-replay-hand_reg["shift"]))
            measurements.append(m)
            im = Image.fromarray(np.ascontiguousarray(rgb[j])).resize((256,256),Image.Resampling.NEAREST)
            draw=ImageDraw.Draw(im)
            for point,color in ((ee,"cyan"),(pad,"yellow"),(obj,"magenta")):
                x,y = 2*point+.5
                if color=="magenta" and not visible:
                    draw.line((x-4,y-4,x+4,y+4),fill=color,width=2)
                    draw.line((x-4,y+4,x+4,y-4),fill=color,width=2)
                else:
                    draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
            draw.text((4,4),f"{kind} {sample}  t={j}",fill="white",stroke_width=1,stroke_fill="black")
            shots.append(im)
        canvas=Image.new("RGB",(256*4,256*2))
        for i,k in enumerate(np.round(np.linspace(0,len(shots)-1,8)).astype(int)):
            canvas.paste(shots[k],((i%4)*256,(i//4)*256))
        canvas.save(OUT/f"{kind}_projection.png")
        result = dict(sample=sample,frames_available=len(rgb),schema=schema,rows=measurements,
                      focal_px=float(cam[2]),principal_px=[63.5,63.5],
                      dense_eef_uv=project(state[:,:3],cam).tolist(),dense_material_uv=np.asarray(object_path).tolist())
        if kind=="cf":
            cv2.setNumThreads(1)
            gray = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in rgb]
            pts = np.float32([[measurements[0]["object"]]])
            lk(gray[:3],pts)
            timings=[]
            for _ in range(3):
                start=time.perf_counter()
                coords=lk(gray,pts)[0]
                timings.append(time.perf_counter()-start)
            result["lk"]=dict(seconds=timings,points=1,frames=len(rgb),device="CPU",vs_replay_px=[
                float(np.linalg.norm(coords[m["t"]]-m["object"])) for m in measurements])
            result["cuda_template"]=benchmark_cuda_point(gray,pts[0,0],measurements)
        return result
    finally:
        env.close()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=json.loads((SOURCE/"split.json").read_text())["splits"]["train"]
    assert [9,10] in train["experts"] and 2589 in train["samples"]
    row=next(r for r in map(json.loads,(DATA/"samples.jsonl").open()) if r["sample_id"]==2589)
    ctx=next(r for r in map(json.loads,(DATA/"contexts.jsonl").open()) if r["context_id"]==row["context_id"])
    assert row["task_id"]==9 and ctx["parent_id"] in train["parents"]
    result=dict(train_experts=len(train["experts"]), train_cf=len(train["samples"]))
    for k,args in (("expert",dict(demo=Demo(10))),("cf",dict(row=row,context=ctx))):
        result[k]=audit(k,**args)
        (OUT/"train_projection.json").write_text(json.dumps(result,indent=2)+"\n")
        print(k,[(m["t"],m["ee_vs_replay_px"],m.get("ee_vs_rgb_registered_px"),m["book_reg"]) for m in result[k]["rows"]],flush=True)


if __name__=="__main__":
    main()
