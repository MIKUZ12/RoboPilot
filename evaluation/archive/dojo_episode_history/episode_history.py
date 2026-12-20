"""Bounded public execution history for a single RoboDojo rollout.

Every input is a camera, the measured canonical EEF20 or an instruction/command
that has been returned to the simulator. There is deliberately no task reader,
judge, reward input, file reader or state API in this module.
"""
from __future__ import annotations
from collections import deque
import base64
import hashlib
import json
import cv2
import numpy as np

CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")
COLORS = ((242, 193, 57), (100, 153, 255))  # OpenCV BGR
LIGHT = (238, 243, 248)
MUTED = (172, 188, 200)
BACKGROUND = (37, 30, 23)
CAPTION = """Execution evidence for THIS attempt only. The next panel is HISTORY.
B numbers are returned blocks. t counts actual control steps. A shared endpoint
is one observation. A re-ask at the same t is no motion. Intent describes a
request, including words such as 'first' or 'hold'. Check it against motion,
both wrists and object state. Never use an intent as evidence it succeeded.
The curves use measured grasp-centre z (mm, same 150.1 mm tool offset as LIVE)
and jaw opening (0..1). Native TCP summaries use a 145 mm offset. Low and
high turns are kinematic candidates, NOT contacts, clicks, counts or rewards.
Some images are omitted. A missing turn does not imply no motion. Distinguish
confirmed effects, possible repeats and unknown outcomes. For sequence/count
tasks reconcile the whole visible sequence before acting. Never reset the count
just because a new block starts. If uncertain, mention the relevant t or block
in check.condition, protect established progress, and choose a verifiable next
step. Do not repeat an irreversible motion just to test it. If WAM moved against
a hold instruction, consider a safe direct correction only when already allowed.
ONLY the final LIVE T-shape can provide output coordinates. Do not copy pixels
from these historical views or treat them as current. No extra output fields.
"""


def xyzg(canonical):
    """Map Steer-S1 canonical TCP to world mm + measured jaw opening."""
    a = np.asarray(canonical, np.float64)
    if a.shape[-1:] != (20,) or not np.isfinite(a).all():
        raise ValueError("a finite canonical EEF20 is required")
    x = a.reshape(*a.shape[:-1], 2, 10)
    # Steer-S1 canonical TCP is at 145 mm along link6 X. The official
    # Astra tool reports the grasp centre at 150.1 mm. In the canonical
    # tool basis, the source X direction is column 3 (cross of R6 columns).
    axis = np.cross(x[..., 3:6], x[..., 6:9])
    norm = np.linalg.norm(axis, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("invalid 6D orientation")
    v = x[..., [1, 0, 2, 9]] * [-1000, 1000, 1000, 1]
    v[..., :3] += (axis/norm)[..., [1, 0, 2]] * [-5.1,5.1,5.1]
    return v


def turns(signal, travel=14.0):
    """Alternating reversals with >= travel on BOTH flanks, no artificial turn at the cut."""
    out = []
    low = high = 0
    going = 0
    for i, v in enumerate(signal):
        if v > signal[high]:
            high = i
        if v < signal[low]:
            low = i
        if going >= 0 and signal[high] - v >= travel:
            if going > 0:
                out.append((high, "high"))
            going, low = -1, i
        elif going <= 0 and v - signal[low] >= travel:
            if going < 0:
                out.append((low, "low"))
            going, high = 1, i
    return out


def _small_rgb(rgb, width):
    if rgb is None:
        return None
    a = np.asarray(rgb)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("public camera must be RGB uint8")
    bgr = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    if bgr.shape[1] > width:
        bgr = cv2.resize(bgr, (width, round(width*bgr.shape[0]/bgr.shape[1])),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 89])
    if not ok:
        raise IOError("history thumbnail")
    return bytes(buf)


def _shot(frame, camera, width, height, where=None):
    raw = frame[camera]
    if not raw:
        z = np.zeros((height, width, 3), np.uint8)
        _text(z, "No camera", 10, height//2, MUTED)
        return z
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if where is not None:
        # Static arx_x5 head calibration used for a visual crop only.
        x, y, z = where[:3] / 1000
        c, s = np.cos(np.pi/6), np.sin(np.pi/6)
        depth = s*(y + .41) - c*(z - 1.308)
        if depth > .001:
            u = .5 + 288.132541*x / (640*depth)
            v = .5 - 288.132541*(c*(y+.41) + s*(z-1.308)) / (480*depth)
            if 0 <= u < 1 and 0 <= v < 1:
                h, w = img.shape[:2]
                dx, dy = int(w*.36), int(h*.36)
                i = int(np.clip(u*w-dx//2, 0, w-dx))
                j = int(np.clip(v*h-dy//2, 0, h-dy))
                img = img[j:j+dy, i:i+dx]
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _text(a, s, x, y, color=LIGHT, scale=.45):
    cv2.putText(a, str(s), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def _compact(s, n=105):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n-1]+"…"


def _round(x):
    return np.rint(x).astype(int).tolist()


class ExecutionHistory:
    """One instance per episode. 8 blocks of pictures, 12 text records, bounded context."""
    def __init__(self, span=256, records=12, panels=8):
        if not (32 <= span <= 384 and 1 <= records <= 16 and 3 <= panels <= 8):
            raise ValueError("history bounds")
        self.span, self.panels = span, panels
        self.frames = deque(maxlen=span+1)
        self.records = deque(maxlen=records)
        self.pending = None
        self.tick = -1
        self.blocks = 0
        self.cache = None

    def observe(self, tcp, cameras):
        pose = xyzg(tcp)
        if pose.shape != (2, 4) or CAMERAS[0] not in cameras:
            raise ValueError("one public observation with a head view is required")
        if self.tick >= 0 and self.pending is None:
            raise RuntimeError("observation has no pending control")
        if self.pending is not None and self.tick - self.pending["start"] >= len(self.pending["command"]):
            raise RuntimeError("more observed transitions than controls")
        imgs = tuple(_small_rgb(cameras.get(k), w) for k, w in zip(CAMERAS, (640, 260, 260)))
        self.tick += 1
        self.frames.append((self.tick, pose, imgs))
        self.cache = None

    def sent(self, decision, route, subtask, cmd_tcp):
        if self.tick < 0 or self.pending is not None or route not in ("WAM", "KEYPOSE", "HOLD"):
            raise RuntimeError("invalid command boundary")
        cmd = xyzg(cmd_tcp)
        if cmd.ndim != 3 or not 1 <= len(cmd) <= 32:
            raise ValueError("1..32 canonical commands per block")
        self.pending = dict(block=self.blocks, decision=int(decision), route=route,
                            start=self.tick, intent=_compact(subtask), command=cmd)
        self.cache = None

    def finish(self, terminal=False):
        """Only book actual transitions. No synthetic tail when a simulator stops early."""
        p = self.pending
        if p is None:
            return
        n = self.tick - p["start"]
        if n != len(p["command"]) and not terminal:
            raise RuntimeError("planning before completion of a control stream")
        self.pending = None
        if not n:
            return
        z = np.stack([v[1] for v in list(self.frames)[-n-1:]])
        cmd = p["command"][:n]
        row = {k:v for k,v in p.items() if k != "command"}
        row.update(end=self.tick, issued=len(p["command"]), observed=n)
        for i, arm in enumerate("LR"):
            a = z[:, i]
            move = np.linalg.norm(a[:, :3]-a[:1, :3], axis=1)
            intended = np.linalg.norm(cmd[:, i, :3]-a[:1, :3], axis=1)
            err = np.linalg.norm(cmd[:, i, :3]-a[1:, :3], axis=1)
            row[arm] = dict(dxyz=_round(a[-1, :3]-a[0, :3]),
                            z=_round(a[[0, a[:, 2].argmin(), a[:, 2].argmax(), -1], 2]),
                            jaw=np.round(a[[0, -1], 3], 2).tolist(),
                            movement=_round(np.array([intended.max(), move.max(), err.mean()])))
        self.records.append(row)
        self.blocks += 1
        self.cache = None

    def evidence(self):
        if self.pending is not None:
            raise RuntimeError("unfinished command at planning time")
        if not self.records:
            return None
        if self.cache is not None:
            return self.cache
        f = list(self.frames)
        t = np.array([p[0] for p in f])
        a = np.stack([p[1] for p in f])
        first = int(t[0])
        extrema = []
        for i in range(2):
            for u, kind in turns(a[:, i, 2]):
                extrema.append((int(t[u]), i, kind))
        # Bound visual tokens. Include separated lows and their subsequent peaks
        # before other views. If little vertical motion, use lateral/jaw motion.
        extrema.sort()
        lows = [r for r in extrema if r[2] == "low"][-max(1, self.panels-3):]
        highs = [r for r in extrema if r[2] == "high" and (not lows or r[0] > lows[0][0])]
        priority = lows[::-1] + highs[::-1] + extrema[::-1]
        def active(i):
            h = a[max(0,i-8):i+1]
            return int(np.argmax(np.linalg.norm(h[:, :, :3]-h[:1, :, :3], axis=2).max(0)
                                 + 40*np.ptp(h[:, :, 3], axis=0)))
        selected = {int(t[-1]): (active(len(t)-1), "end")}
        for step, arm, kind in priority:
            if len(selected) >= self.panels:
                break
            if all(abs(step-x) >= 2 for x in selected):
                selected[step] = (arm, kind)
        focus = max(0, len(t)-1-96)
        ids = np.linspace(focus, len(t)-1, min(41, len(t)-focus), dtype=int)
        while len(selected) < self.panels:
            dist = np.abs(t[ids, None] - np.array(list(selected))[None]).min(1)
            if max(dist) < 2:
                break
            k = int(ids[dist.argmax()])
            selected[int(t[k])] = (active(k), "view")
        panels = [dict(t=x, arm="LR"[i], kind=k,
                       xyz_mm=_round(a[x-first, i, :3]), jaw=round(float(a[x-first,i,3]),2))
                  for x,(i,k) in sorted(selected.items())]
        meta = dict(through=self.tick, visual_start=first, executed_blocks=self.blocks,
                    records=list(self.records), panels=panels,
                    recent_z_turns=[[s,"LR"[i],k,int(round(a[s-first,i,2]))]
                                    for s,i,k in extrema[-24:]])
        body = []
        for r in meta["records"]:
            line = f"B{r['block']} {r['route']} t{r['start']}-{r['end']} wanted: {r['intent']}"
            for arm in "LR":
                x = r[arm]
                if max(x["movement"][:2]) < 6 and abs(x["jaw"][1]-x["jaw"][0]) < .07:
                    line += f" | {arm} quiet"
                else:
                    line += f" | {arm} Δ{x['dxyz']} Z{x['z']} jaw{x['jaw']} move{x['movement']}"
            body.append(line)
        text = (CAPTION + "Δ=measured change XYZ mm. Z=start/min/max/end mm. "
                "jaw=start/end. move=requested max/observed max/mean tracking error mm.\n"
                + "\n".join(body) + "\nVisible z reversals [t,arm,low/high,mm], most recent 24 at most: "
                + json.dumps(meta["recent_z_turns"],separators=(",",":")))
        jpg = _render(f, t, a, meta)
        meta["jpeg_sha256"] = hashlib.sha256(jpg).hexdigest()
        meta["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        self.cache = (meta, text, jpg)
        return self.cache

    def attach(self, content, decision):
        ev = self.evidence()
        if ev is None:
            return content
        _, text, jpg = ev
        if not any(c.get("camera_name")=="vlm_tshape" for c in content):
            raise ValueError("no live T-shape, refusing ambiguous coordinates")
        return [dict(type="text", text=text),
                dict(type="image_url", decision=int(decision), camera_name="execution_history",
                     image_url=dict(url="data:image/jpeg;base64,"+base64.b64encode(jpg).decode(),
                                    detail="high")),
                dict(type="text", text="END OF HISTORY. LIVE request follows. Use the final LIVE T-shape for every coordinate."),
                *content]


def _render(f, t, a, meta):
    width, height = 1480, 780
    canvas = np.full((height, width, 3), BACKGROUND, np.uint8)
    _text(canvas, f"PAST EXECUTION    /    t{t[0]} - t{t[-1]}     |     OBSERVED MOTION   (not verified contacts)",
          20, 30, LIGHT, .62)
    for i, label in enumerate(("LEFT", "RIGHT")):
        _text(canvas, label, 1210+106*i, 30, COLORS[i], .6)
    lo, hi = int(t[0]), int(t[-1])
    def px(x):
        return int(round(84+(x-lo)*1365/max(1, hi-lo)))
    # Block strip and continuous curves share the same time axis.
    for r in meta["records"]:
        if r["end"] <= lo:
            continue
        left, right = px(max(r["start"],lo)), px(r["end"])
        color = {"KEYPOSE": (108, 99, 66), "HOLD": (92, 66, 80), "WAM": (81, 70, 54)}[r["route"]]
        cv2.rectangle(canvas, (left, 47), (right-1,74), color, -1)
        cv2.line(canvas, (left, 47), (left,290), (95,83,70))
        if right-left > 61:
            _text(canvas, f"B{r['block']} {r['route']}" if right-left>119 else f"B{r['block']}",
                  left+8,66,LIGHT,.47)
    low = np.floor(np.min(a[:,:,2])/10.)*10 - 5
    high = max(low+40, np.ceil(np.max(a[:,:,2])/10.)*10+5)
    for col, y, h, mn, mx in [(2,94,119,low,high),(3,238,50,0.,1.)]:
        _text(canvas, "Z mm" if col==2 else "JAW", 15,y+h//2+4,MUTED,.46)
        for k,ve in [(0,mx),(h,mn)]:
            cv2.line(canvas,(81,y+k),(1454,y+k),(84,75,62),1)
            _text(canvas,f"{ve:.0f}",19,y+k+5,MUTED)
        for arm in range(2):
            path = np.array([(px(tt),int(round(y+h*(mx-x)/(mx-mn))))
                             for tt,x in zip(t,a[:,arm,col])],np.int32)
            cv2.polylines(canvas,[path],False,COLORS[arm],2,cv2.LINE_AA)
    for u in np.unique(np.linspace(t[0],t[-1],min(9,len(t)),dtype=int)):
        _text(canvas, f"t{u}", px(u)-17, 310, MUTED,.42)
    for j, panel in enumerate(meta["panels"]):
        arm = "LR".index(panel["arm"])
        color = COLORS[arm]
        u = panel["t"]
        k = u-lo
        cx = px(u)
        cy = int(round(94+119*(high-a[k,arm,2])/(high-low)))
        cv2.circle(canvas,(cx,cy),5,color,-1,cv2.LINE_AA)
        cv2.circle(canvas,(cx,cy),6,LIGHT,1,cv2.LINE_AA)
        x = 16+j*182
        _text(canvas, "t%d   %s   %s"%(u,panel["arm"],panel["kind"]),x+1,346,color,.5)
        _text(canvas, "%d mm   jaw %.2f"%(panel["xyz_mm"][2],panel["jaw"]),x+1,367,LIGHT,.42)
        for row, cam in enumerate([0,arm+1]):
            y=382+row*154
            canvas[y:y+132,x:x+176] = _shot(f[k][2],cam,176,132, a[k,arm] if cam==0 else None)
        _text(canvas, "XY  %d, %d"%tuple(panel["xyz_mm"][:2]),x+1,696,MUTED,.43)
    cv2.line(canvas,(16,716),(1464,716),(86,75,64))
    _text(canvas, "Top: head crop near measured TCP.  Bottom: indicated wrist.  XY shown in world mm.  Left to right: earlier to later.",
          18,743,LIGHT,.52)
    _text(canvas, "An extremum is a motion cue only.  Use the separate LIVE image for planning.  t is the observed control index.",
          18,766,MUTED,.48)
    ok, raw = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY,92])
    if not ok:
        raise IOError("history panel")
    return bytes(raw)
