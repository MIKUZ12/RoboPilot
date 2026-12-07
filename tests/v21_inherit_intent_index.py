"""Build the V2.1 inherited-intent Train index from frozen synchronized inventories."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256, file_digest
import json
from pathlib import Path
import sqlite3

import h5py
import numpy as np

from wan_v2_event_contract import LENGTHS, condition_path, load_window
from wan_robomaster_v0_data import split

MODES = {"MOVE_OPEN": 0, "GRASP": 1, "MOVE_CLOSED": 2, "RELEASE": 3}
TERMINAL = {"MOVE_OPEN": "OPEN", "GRASP": "CLOSE", "MOVE_CLOSED": "CLOSE", "RELEASE": "OPEN"}
GOAL_HELD = {"GOAL_COMPLETE_HELD", "GOAL_COMPLETE_TARGET_SUPPORTED"}
FROZEN_BASE_COUNTS = {"expert": 76364, "cf": 66427}
TAILS = (4, 8, 12)
ENDPOINT_TAIL_STATUS = "isolated_endpoint_tail"

SCHEMA = """
CREATE TABLE episode(
 id INTEGER PRIMARY KEY, physical_episode_id TEXT UNIQUE NOT NULL, source TEXT NOT NULL,
 task INT NOT NULL, episode INT NOT NULL, fork TEXT, frames INT NOT NULL, record TEXT NOT NULL);
CREATE TABLE operation(
 id TEXT PRIMARY KEY, episode_id INT NOT NULL REFERENCES episode(id), pool TEXT NOT NULL,
 start INT NOT NULL, end INT NOT NULL, terminal TEXT NOT NULL, mode TEXT, mode_valid INT NOT NULL,
 path TEXT, path_valid INT NOT NULL, subtask TEXT, subtask_valid INT NOT NULL,
 object_id TEXT, object_mask TEXT NOT NULL, provenance TEXT NOT NULL);
CREATE TABLE path_variant(
 operation_id TEXT NOT NULL REFERENCES operation(id), variant TEXT NOT NULL,
 path TEXT NOT NULL, status TEXT NOT NULL, PRIMARY KEY(operation_id,variant)) WITHOUT ROWID;
CREATE TABLE window_span(
 operation_id TEXT NOT NULL REFERENCES operation(id), episode_id INT NOT NULL REFERENCES episode(id),
 start INT NOT NULL, stop INT NOT NULL, length INT NOT NULL, status TEXT NOT NULL,
 PRIMARY KEY(operation_id,start,length)) WITHOUT ROWID;
CREATE TABLE physical_window(
 episode_id INT NOT NULL REFERENCES episode(id), t INT NOT NULL, length INT NOT NULL,
 historical INT NOT NULL, PRIMARY KEY(episode_id,t,length)) WITHOUT ROWID;
CREATE TABLE data_evidence(operation_id TEXT, kind TEXT, record TEXT);
CREATE TABLE predecessor_pair(kind TEXT, record TEXT);
CREATE INDEX operation_pool ON operation(pool,episode_id);
CREATE INDEX span_physical ON window_span(episode_id,length,start,stop);
CREATE VIEW condition_route AS
 SELECT id AS operation_id,'PATH' AS intent_type FROM operation WHERE path_valid
 UNION ALL SELECT id,'SUBTASK' FROM operation WHERE subtask_valid;
"""


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def read(path):
    return json.loads(path.read_text())


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def digest(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def connect(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def inherited_mode(old):
    """Use accepted semantics. Aperture is not an additional label-eligibility rule."""
    kind, terminal = old["operation"], old["terminal"]
    event = (old.get("event") or {}).get("event")
    if terminal == "CLOSE":
        if kind == "PICK" or kind == "RECOVERY" and event == "GRASP_COMPLETE":
            return "GRASP"
        if kind == "MOVE" or event in GOAL_HELD:
            return "MOVE_CLOSED"
    if terminal == "OPEN":
        if event == "RELEASE_COMPLETE":
            return "RELEASE"
        if kind == "MOVE":
            return "MOVE_OPEN"
    return None


def valid_path(value):
    if value is None:
        return False
    points = np.asarray(value)
    return bool(points.shape == (32, 2) and np.isfinite(points).all()
                and (points >= -32).all() and (points <= 159).all())


def write_csv(path, rows, fields=None):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def adjacent(starts):
    if not starts:
        return
    s = previous = starts[0]
    for t in starts[1:]:
        if t != previous + 1:
            yield s, previous + 1
            s = t
        previous = t
    yield s, previous + 1


class Index:
    def __init__(self, db, episodes):
        self.db = db
        self.episodes = episodes
        self.exact = defaultdict(set)
        self.physical = defaultdict(set)
        self.mode_coverage = defaultdict(set)
        self.label_coverage = defaultdict(set)
        self.pool_ops = defaultdict(set)
        self.pool_conditions = Counter()
        self.scope_ops = {}
        self.failures = []

    def operation(self, oid, rid, pool, start, end, terminal, mode, path, subtask, obj, provenance):
        assert 0 <= start < end < self.episodes[rid]["frames"]
        assert mode in MODES or mode is None
        assert mode is None or terminal == TERMINAL[mode]
        path_ok = valid_path(path)
        if path is not None and not path_ok:
            self.failures.append((oid, rid, "invalid_stored_32_point_path"))
        valid_subtask = bool(subtask and subtask.strip())
        mask = dict(kind="zero" if obj is None else "current_instance", object_id=obj)
        self.db.execute("INSERT INTO operation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            oid,rid,pool,start,end,terminal,mode,int(mode is not None),compact(path) if path_ok else None,
            int(path_ok),subtask if valid_subtask else None,int(valid_subtask),obj,compact(mask),compact(provenance)))
        self.scope_ops[oid] = (rid, pool, start, end, mode, path_ok, valid_subtask)

    def supervision(self, oid, starts, length, status):
        if not starts:
            return
        rid, pool, s, e, mode, path_ok, subtask_ok = self.scope_ops[oid]
        assert length in LENGTHS and s <= starts[0] <= starts[-1] <= e-length
        assert path_ok or subtask_ok
        if length != 16:
            assert starts == [e-length]
        self.db.executemany("INSERT INTO window_span VALUES (?,?,?,?,?,?)",
                            ((oid,rid,a,b,length,status) for a,b in adjacent(starts)))
        src = self.episodes[rid]["source"]
        keys = {(rid,t,length) for t in starts}
        self.exact[src, pool, length].update(keys)
        self.pool_ops[src,pool,length].add(oid)
        self.physical[src].update(keys)
        for name, valid in (("mode_valid",mode is not None),("path_valid",path_ok),("subtask_valid",subtask_ok)):
            if valid:
                self.label_coverage[src, pool, length, name].update(keys)
        self.mode_coverage[src,pool,length,mode or "Legacy"].update(keys)
        self.pool_conditions[src,pool,length] += len(starts)

    def variant(self, oid, name, path, status):
        assert valid_path(path)
        self.db.execute("INSERT INTO path_variant VALUES (?,?,?,?)", (oid,name,compact(path),status))


def sources(parent, prior, final):
    train = split("train")
    ex = {tuple(x) for x in train["experts"]}
    cf = set(train["samples"])
    contexts = set(train["contexts"])
    episodes = {}
    with connect(parent/"operations.sqlite") as old:
        for a in old.execute("SELECT rowid,source_json FROM episode"):
            r = json.loads(a["source_json"])
            assert a["rowid"] == r["row"]
            if r["source"] == "expert":
                assert (r["task"],r["episode"]) in ex
                assert r.get("observation_contract") == "canonical-resync-expert-post-forward-v1"
            else:
                assert r["source"] == "cf" and r["episode"] in cf and r["context"] in contexts
            r["physical_episode_id"] = f"{r['source']}:{r['task']}:{r['episode']}"
            episodes[a["rowid"]] = r
    assert Counter(x["source"] for x in episodes.values()) == {"expert":442, "cf":3399}
    assert len({x["physical_episode_id"] for x in episodes.values()}) == len(episodes)
    by_op = defaultdict(list)
    baseline = {}
    for src, expected in FROZEN_BASE_COUNTS.items():
        path = final/f"{src}_16_index.jsonl.gz"
        assert digest(path) == read(final/"manifest.json")["files"][path.name]
        before = len(baseline)
        for w in records(path):
            key = (w["row"],w["t"],16)
            assert key not in baseline and episodes[w["row"]]["source"] == w["source"] == src
            assert w["length"] == 16
            baseline[key] = w["operation_id"]
            by_op[w["operation_id"]].append((w["row"],w["t"]))
        assert len(baseline)-before == expected
    old_ops = {}
    for path in (final/"expert_operations_raw.jsonl.gz", prior/"operations.jsonl"):
        for o in records(path):
            if o["id"] not in by_op or (path.suffix == ".gz") != (o["source"] == "expert"):
                continue
            assert o["id"] not in old_ops
            old_ops[o["id"]] = o
    assert old_ops.keys() == by_op.keys()
    return episodes, baseline, by_op, old_ops


def add_episode(db,rid,r):
    db.execute("INSERT INTO episode VALUES(?,?,?,?,?,?,?,?)", (rid,r["physical_episode_id"],r["source"],r["task"],
               r["episode"],r.get("fork_hash"),r["frames"],compact(r)))


def add_baseline(ix, portable, old_ops, starts):
    portable_meta = {d["legacy_id"]:d for (blob,) in portable.execute(
                     "SELECT record FROM operation WHERE origin='historical'") for d in [json.loads(blob)]}
    assert portable_meta.keys() == old_ops.keys()
    for oid,o in old_ops.items():
        p = portable_meta[oid]
        rid, s, e = o["row"],o["start"],o["end"]
        assert all(r == rid for r,_ in starts[oid])
        t_values = sorted(t for _,t in starts[oid])
        mode = inherited_mode(o)
        text = p.get("subtask") if p.get("object") == o.get("object") else None
        if o.get("object") == "flat_stove_1":
            text = None
        history = dict(legacy_operation=o["operation"], legacy_id=oid, basis=o["basis"],
                       event=o.get("event"), quality=o["quality"], previous_expression=p["expression"],
                       previous_audit_mode=p["mode"], inherited=True)
        assert valid_path(o["path"])
        ix.operation(oid,rid,"historical",s,e,o["terminal"],mode,o["path"],text,o["object"],history)
        ix.supervision(oid,t_values,16,"ready")
        if text is None and p.get("subtask") and p.get("object") != o.get("object"):
            # The earlier fixed-fixture review provides a separate text condition with its own OBJ.
            fid = f"{oid}:fixture_text"
            ix.operation(fid,rid,"fixture_text",s,e,o["terminal"],mode,None,p["subtask"],p["object"],
                         history | dict(source_operation=oid, fixture_evidence=p.get("confirmation_origin")))
            ix.supervision(fid,t_values,16,"ready")
    return portable_meta


def add_existing_locals(ix, old):
    anchors = defaultdict(set)
    for rid,t in old.execute("SELECT rowid,t FROM physical WHERE length=16"):
        anchors[rid].add(t)
    for rid,pool,blob in old.execute("SELECT rowid,pool,record FROM operation WHERE pool NOT IN ('D0','CF_FULL')"):
        o = json.loads(blob)
        oid = o["id"]
        ix.operation(oid,rid,pool,o["start"],o["end"],o["terminal"],o["mode"],o["path"],None,o["object"],
                     dict(origin="sealed_v21_multiscale", original_overlaps=o.get("original_overlaps")))
        ts = [t for t in range(o["start"],o["end"]-15) if t in anchors[rid]]
        ix.supervision(oid,ts,16,"ready")


def add_light_bank(ix, parent, old, final):
    stored = set()
    for a in records(final/"expert_very_light_bank.jsonl.gz"):
        oid = a["operation_id"]
        if a["eligible"] and oid in ix.scope_ops:
            ix.variant(oid,"light_1_2px",a["path"],"existing_canonical_expert_augmentation")
            stored.add(oid)
    bank = parent/"drawn_light_variants.jsonl.gz"
    for a in records(bank):
        if not a["eligible"]:
            continue
        rec = old.execute("SELECT record FROM operation WHERE _rowid_=?",(a["op_pk"],)).fetchone()
        if rec is None:
            continue
        d = json.loads(rec[0])
        if d["source"] != "expert":
            continue
        oid = d["legacy_id"] if d["pool"] == "D0" else d["id"]
        if oid in ix.scope_ops and oid not in stored:
            ix.variant(oid,"light_1_2px",a["path"],"existing_augmentation")
            stored.add(oid)


def add_portable_overlays(ix, portable, prior_root):
    ts = defaultdict(list)
    for oid,_,s,e,_ in portable.execute("SELECT operation_id,rowid,u,v,scope FROM complete_window_span ORDER BY u"):
        ts[oid].extend(range(s,e))
    fixture_tails = defaultdict(list)
    for x in records(prior_root/"additional_isolated_fixture_tails.jsonl.gz"):
        fixture_tails[x["op"]].append((x["t"],x["valid_length"]))
    for (blob,) in portable.execute("""SELECT record FROM operation WHERE
            origin IN ('same_target_retry_overlay','visual_fixture_rotate','fixture_detach_candidate')"""):
        d = json.loads(blob)
        oid = d["id"]
        if d["origin"] == "visual_fixture_rotate":
            path = None
        elif d["origin"] == "same_target_retry_overlay":
            path = d["execution_path"]
        else:
            # The retained physical detachment requires a local path, cut from the same real archive.
            from v21_portable_finalize_index import get_geometry, path_record
            _,_,_,uv,valid,_ = get_geometry(ix.episodes[d["row"]])
            assert valid[d["start"]:d["end"]+1].all()
            path = path_record(uv[d["start"]:d["end"]+1])
        ix.operation(oid,d["row"],d["origin"],d["start"],d["end"],TERMINAL[d["mode"]],d["mode"],path,
                     d.get("subtask"),d["object"],{k:v for k,v in d.items() if k not in ("execution_path","intent_path","motion")})
        ix.supervision(oid,sorted(set(ts[oid])),16,"ready")
        if d.get("intent_path") is not None:
            ix.variant(oid,"simplified_retry_intent",d["intent_path"],"retained_intent_path_candidate")
        for t,n in fixture_tails[oid]:
            ix.supervision(oid,[t],n,"isolated_fixture_tail")
    # Raw actuator hypotheses stay retrievable from the prior compact inventory. Never overwrite the inherited labels.
    ix.db.execute("CREATE TABLE local_proposal_span AS SELECT * FROM predecessor.local_start_span")
    ix.db.execute("""CREATE TABLE raw_proposal_operation AS
                   SELECT id,rowid,source,mode AS mode_hypothesis,0 AS mode_valid,origin,s,e,
                   json_extract(record,'$.dense_path_valid') AS path_valid,
                   NULL AS subtask,0 AS subtask_valid,record AS predecessor_evidence
                   FROM predecessor.operation WHERE origin LIKE 'raw_%'""")


def add_tail_catalog(ix, old, phase1, old_ops):
    seen = set()
    for oid,t,length,event,_ in old.execute("SELECT op,t,length,event,reason FROM tail"):
        if oid in ix.scope_ops:
            key = oid,t,length
        else:
            mapped = old.execute("SELECT json_extract(record,'$.legacy_id') FROM operation WHERE id=?",(oid,)).fetchone()
            if mapped is None or mapped[0] not in ix.scope_ops:
                continue
            key = mapped[0],t,length
        if key not in seen:
            ix.supervision(key[0],[t],length,"isolated_existing_tail")
            seen.add(key)

    old_tail_rows = []
    additional_ids = set()
    for source in FROZEN_BASE_COUNTS:
        for length in TAILS:
            for w in records(phase1/f"{source}_{length:02d}_index.jsonl.gz"):
                key = w["operation_id"],w["t"],length
                if key in seen:
                    continue
                old_tail_rows.append(w)
                if key[0] not in ix.scope_ops:
                    additional_ids.add(key[0])
    additional = {o["id"]:o for o in records(phase1/"operations.jsonl") if o["id"] in additional_ids}
    for w in old_tail_rows:
        oid,t,length = w["operation_id"],w["t"],w["length"]
        o = old_ops.get(oid, additional.get(oid))
        if o is None or o["end"] != t+length or o["start"] > t or not valid_path(o.get("path")):
            ix.db.execute("INSERT INTO data_evidence VALUES(?,?,?)",
                          (oid,"preserved_predecessor_tail_version",compact(w)))
            continue
        if oid not in ix.scope_ops:
            mode = inherited_mode(o)
            ix.operation(oid,o["row"],"archived_tail_only",o["start"],o["end"],o["terminal"],mode,o["path"],None,o["object"],
                         dict(origin="sealed_phase1_event_tail", event=o.get("event"), legacy_operation=o["operation"]))
        if (oid,t,length) not in seen:
            ix.supervision(oid,[t],length,"isolated_existing_tail")
            seen.add((oid,t,length))


def replay_physical_id(b, f):
    # Both condition aliases and old pair membership collapse to the actual executed trace.
    identity = sha256(b["initial_fingerprint"].encode())
    identity.update(np.ascontiguousarray(f["sim_integration_state"][:]).tobytes())
    identity.update(np.ascontiguousarray(f["actions"][:]).tobytes())
    return f"reverse-replay:{identity.hexdigest()}"


def add_reverse(ix, parent):
    reverse_path = parent/"reverse_pilot/verified_pools.json"
    reverse = read(reverse_path)
    assert reverse["split"] == "Train"
    eligible = [b for b in reverse["audited_branches"] if b["pool_eligible"]]
    files = {}
    identities = {}
    for b in eligible:
        parent_episode = ix.episodes[b["row"]]
        assert parent_episode["source"] == "expert"
        assert (parent_episode["task"],parent_episode["episode"]) == (b["task"],b["episode"])
        with h5py.File(b["file"],"r") as f:
            identity = replay_physical_id(b,f)
            frames = len(f["proprio"])
            assert f.attrs["initial_fingerprint"] == b["initial_fingerprint"]
            assert f.attrs["episode_train_source"] == b["episode"]
            assert np.array_equal(f["frame_index"][:],np.arange(frames)) and len(f["actions"]) == frames-1
        if identity in identities:
            files[b["file"]] = identities[identity]
            continue
        rid = max(ix.episodes)+1
        r = dict(source="reverse",row=rid,task=b["task"],episode=b["episode"],frames=frames,
                 fork_hash=b["initial_fingerprint"],path=b["file"],physical_episode_id=identity,
                 parent_physical_episode_id=parent_episode["physical_episode_id"],
                 origin="executed_reverse_expert_pilot")
        ix.episodes[rid] = r
        add_episode(ix.db,rid,r)
        oid = f"{rid}:reverse"
        identities[identity] = files[b["file"]] = oid
        s,e = b["operation"]
        obj = b["object"] if b["mode"] == "MOVE_CLOSED" else None
        ix.operation(oid,rid,"reverse_real",s,e,TERMINAL[b["mode"]],b["mode"],b["path"],None,obj,
                     dict(parent_id=parent_episode["physical_episode_id"], kind=b["kind"], sign=b["sign"],
                          prior_file=b["file"], prior_video=b["video"]))
        ix.supervision(oid,list(range(s,e-15)),16,"ready")

    for p in reverse["D7"]:
        assert all(b["file"] in files for b in p["branches"])
        ix.db.execute("INSERT INTO predecessor_pair VALUES(?,?)",("reverse_real",compact(dict(
                      pair_id=p["initial_fingerprint"],operations=[files[b["file"]] for b in p["branches"]]))))
    return dict(verified_replays=len(eligible),indexed_unique_replays=len(identities),
                verified_reverse_subset=len(reverse["D6"]),pairs_indexed=len(reverse["D7"]))


def add_quality_evidence(ix, parent, final, baseline):
    prior = parent/"mode-mapping-revision-D2SNLIJ4/operation_review.jsonl"
    interesting = []
    for d in records(prior):
        if d["disposition"] != "true_anomaly":
            continue
        affected = sorted(t for (rid,t,n),oid in baseline.items() if oid == d["legacy_id"] and rid == d["row"])
        interesting.append(dict(operation_id=d["legacy_id"],source="expert",task=d["task"],episode=d["episode"],
                                category="prior_confirmed_side_effect",reason=d["decision_reason"],history_windows=len(affected),
                                action_alignment_error=False,path_error=False,disposition="recorded_keep_historical_supervision"))
        ix.db.execute("INSERT INTO data_evidence VALUES(?,?,?)",(d["legacy_id"],"previous_verified_side_effect",compact(d)))
    for item in csv.DictReader((final/"cf_62_raw_pairs_rechecked.csv").open(encoding="utf-8-sig")):
        if item["retained"] == "True":
            ix.db.execute("INSERT INTO predecessor_pair VALUES(?,?)",("quality_cf",compact(item)))
    return interesting


def summarize(ix, baseline):
    joined = set().union(*ix.physical.values())
    baseline_observed = set().union(*(ix.exact[src,"historical",16] for src in FROZEN_BASE_COUNTS))
    assert baseline_observed == baseline.keys()
    ix.db.executemany("INSERT INTO physical_window VALUES (?,?,?,?)",
                      ((*k,int(k in baseline)) for k in sorted(joined)))
    sums = []
    for (src,pool,length),value in sorted(ix.exact.items()):
        sums.append(dict(source=src,pool=pool,length=length,operations=len(ix.pool_ops[src,pool,length]),
                         condition_windows=ix.pool_conditions[src,pool,length],physical_windows=len(value),
                         outside_historical=len(value-baseline.keys()),mode_valid=len(ix.label_coverage[src,pool,length,"mode_valid"]),
                         path_valid=len(ix.label_coverage[src,pool,length,"path_valid"]),
                         subtask_valid=len(ix.label_coverage[src,pool,length,"subtask_valid"])))
    mode = [dict(source=s,pool="historical",mode=m,physical_windows=len(ix.mode_coverage[s,"historical",16,m]))
            for s in FROZEN_BASE_COUNTS for m in (*MODES,"Legacy")]
    global_rows=[]
    for src,keys in sorted(ix.physical.items()):
        for length in LENGTHS:
            lens = {k for k in keys if k[-1] == length}
            if not lens:
                continue
            labels = {k: set().union(*(sets for (s,_,n,name),sets in ix.label_coverage.items()
                                       if (s,n,name) == (src,length,k)))
                      for k in ("mode_valid","path_valid","subtask_valid")}
            global_rows.append(dict(source=src,length=length,physical_windows=len(lens),outside_historical=len(lens-baseline.keys()),
                                    **{k:len(x) for k,x in labels.items()}))
    return sums, mode, global_rows


class InheritedWindows:
    """Resolve independently-valid conditions to immutable real Train supervision."""
    def __init__(self, directory):
        self.db = connect(Path(directory)/"operations.sqlite")

    def close(self):
        self.db.close()

    def load(self, operation_id, t, length=16, route="PATH", variant="raw"):
        o = self.db.execute("""SELECT o.*,e.physical_episode_id,e.record AS archive,e.source FROM operation o
                               JOIN episode e ON e.id=o.episode_id WHERE o.id=?""",(operation_id,)).fetchone()
        if o is None:
            raise KeyError(operation_id)
        span = self.db.execute("""SELECT status FROM window_span WHERE operation_id=? AND length=?
                                  AND start<=? AND ?<stop""",(operation_id,length,t,t)).fetchone()
        if span is None:
            raise ValueError("unindexed window for this operation")
        if route not in ("PATH","SUBTASK") or not o[f"{route.lower()}_valid"]:
            raise ValueError("condition route is unavailable")
        r = json.loads(o["archive"])
        path = json.loads(o["path"]) if route == "PATH" else None
        if variant != "raw":
            if route != "PATH":
                raise ValueError("path variant requires PATH")
            found = self.db.execute("SELECT path FROM path_variant WHERE operation_id=? AND variant=?",
                                    (operation_id,variant)).fetchone()
            if found is None:
                raise ValueError("unindexed path variant")
            path = json.loads(found["path"])

        if r["source"] == "reverse":
            views,fields,a,arm,obj = self.load_replay(r,o,t,length,path)
        else:
            operation = dict(start=o["start"],end=o["end"],object=o["object_id"],terminal=o["terminal"],path=path)
            views,fields,a,arm,obj = load_window(r,operation,t,length,include_path=(route=="PATH"))
        condition = dict(mode=o["mode"],mode_valid=bool(o["mode_valid"]),mode_id=MODES.get(o["mode"]),
                         path=fields[0],path_valid=bool(o["path_valid"]),
                         subtask=o["subtask"] if route=="SUBTASK" else None,subtask_valid=bool(o["subtask_valid"]),
                         object_id=o["object_id"],object_mask=fields[1],terminal_grip=fields[2],proprio=fields[3],
                         current_geometry=fields[4],geometry_valid=fields[5],intent_type=route)
        return dict(views=views,action=a,arm_masks=arm,object_masks=obj,condition=condition,
                    physical_key=(o["physical_episode_id"],t,length),valid_length=length,status=span["status"])

    @staticmethod
    def load_replay(r,o,t,length,path):
        sl = slice(t,t+length+1)
        with h5py.File(r["path"],"r") as f:
            assert np.array_equal(f["frame_index"][sl],np.arange(t,t+length+1))
            views = tuple(f[key][sl] for key in ("agentview_rgb","eye_in_hand_rgb"))
            a = f["actions"][t:t+length]
            arm = f["arm_mask"][sl]
            obj = f["object_mask"][sl] if o["object_id"] else np.zeros_like(arm)
            features = None if path is None else condition_path(path,spatial_samples=True)
            fields = (features,obj[0,None],np.array([o["terminal"]=="OPEN",o["terminal"]=="CLOSE"]),
                      f["proprio"][t],f["current_finger_uv"][t],f["keypoint_valid"][t])
        return views,fields,a,arm,obj


def verify_loader(out, ix, old_ops):
    loader = InheritedWindows(out)
    checks = []
    def sample(query,route="PATH",variant="raw"):
        rec = loader.db.execute(query).fetchone()
        assert rec is not None, query
        oid,t,n = rec
        x = loader.load(oid,t,n,route,variant)
        assert x["action"].shape == (n,7)
        assert x["views"][0].shape == x["views"][1].shape == (n+1,128,128,3)
        assert x["arm_masks"].shape == x["object_masks"].shape == (n+1,128,128)
        c = x["condition"]
        assert (c["path"] is None) == (route == "SUBTASK")
        assert (c["subtask"] is None) == (route == "PATH")
        assert c["object_mask"].shape == (1,128,128)
        if c["object_id"] is None:
            assert not c["object_mask"].any()
        checks.append(dict(operation=oid, physical_key=x["physical_key"], route=route, variant=variant,
                           mode=c["mode"], path_available=c["path_valid"], subtask_available=c["subtask_valid"],
                           rgb_observations=n+1, real_actions=n, status=x["status"]))
        return x
    base = """SELECT o.id,w.start,w.length FROM operation o JOIN window_span w ON w.operation_id=o.id
              JOIN episode e ON e.id=o.episode_id """
    for src in FROZEN_BASE_COUNTS:
        current = sample(base+f"WHERE o.pool='historical' AND e.source='{src}' AND w.length=16 "
                         "AND json_extract(o.provenance,'$.previous_expression')='UNKNOWN' LIMIT 1")
        oid = checks[-1]["operation"]
        original = old_ops[oid]
        prior = load_window(ix.episodes[original["row"]],original,current["physical_key"][1],16)
        assert all(np.array_equal(a,b) for a,b in zip(prior[0],current["views"],strict=True))
        assert np.array_equal(prior[1][0],current["condition"]["path"])
        assert np.array_equal(prior[1][1],current["condition"]["object_mask"])
        assert np.array_equal(prior[1][2],current["condition"]["terminal_grip"])
        assert np.array_equal(prior[2],current["action"])
        checks[-1]["exact_historical_path_mask_terminal_rgb_and_action"] = True
    sample(base+"WHERE o.pool='historical' AND o.mode='MOVE_OPEN' AND o.object_id IS NULL AND w.length=16 LIMIT 1")
    sample(base+"WHERE o.pool='historical' AND o.object_id='flat_stove_1' AND o.mode='GRASP' AND w.length=16 LIMIT 1")
    sample(base+"WHERE o.pool='visual_fixture_rotate' AND w.length=16 LIMIT 1", "SUBTASK")
    sample(base+"WHERE o.pool='fixture_detach_candidate' LIMIT 1")
    sample(base+"WHERE o.pool='reverse_real' LIMIT 1")
    query = base+"WHERE o.pool='same_target_retry_overlay' AND w.length=16 LIMIT 1"
    apply_raw = sample(query)
    apply_simplified = sample(query, variant="simplified_retry_intent")
    assert apply_raw["physical_key"] == apply_simplified["physical_key"]
    assert np.array_equal(apply_raw["action"],apply_simplified["action"])
    assert all(np.array_equal(a,b) for a,b in zip(apply_raw["views"],apply_simplified["views"],strict=True))
    for n in TAILS:
        sample(base+f"WHERE w.length={n} LIMIT 1")
    both = base+"WHERE o.pool='historical' AND o.subtask_valid AND w.length=16 LIMIT 1"
    a,b = sample(both),sample(both,"SUBTASK")
    assert a["physical_key"] == b["physical_key"] and np.array_equal(a["action"],b["action"])
    assert all(np.array_equal(p,q) for p,q in zip(a["views"],b["views"],strict=True))
    original_keys = {i for s in FROZEN_BASE_COUNTS for i in ix.exact[s,"historical",16]}
    saved = {tuple(row) for row in loader.db.execute("SELECT episode_id,t,length FROM physical_window WHERE historical")}
    assert saved == original_keys and len(saved) == sum(FROZEN_BASE_COUNTS.values())
    assert not loader.db.execute("PRAGMA foreign_key_check").fetchall()
    assert loader.db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    loader.close()
    return checks


def build(parent, portable_root, out):
    portability = read(portable_root/"manifest.json")
    final = Path(portability["final_v11_manifest"])
    final_manifest = read(final/"manifest.json")
    assert digest(final/"manifest.json") == portability["final_v11_sha256"]
    phase1 = Path(final_manifest["inherited"]["phase1_final_v1"]["path"]).parent
    episodes, baseline, starts, old_ops = sources(parent, phase1, final)
    out.mkdir(parents=True,exist_ok=True)
    dest = out/"operations.sqlite"
    if dest.exists():
        raise FileExistsError(dest)
    with sqlite3.connect(dest) as db, connect(parent/"operations.sqlite") as prior, connect(portable_root/"portable_index.sqlite") as portable:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=NORMAL")
        db.executescript(SCHEMA)
        db.execute("ATTACH DATABASE ? AS predecessor", (f"file:{portable_root/'portable_index.sqlite'}?mode=ro",))
        for rid,r in episodes.items():
            add_episode(db,rid,r)
        ix = Index(db,episodes)
        print("Index historical operations",flush=True)
        old_labels = add_baseline(ix,portable,old_ops,starts)
        print("Index sealed multiscale operations",flush=True)
        add_existing_locals(ix,prior)
        add_light_bank(ix,parent,prior,final)
        print("Index local semantics, tails and replay",flush=True)
        add_portable_overlays(ix,portable,portable_root)
        add_tail_catalog(ix,prior,phase1,old_ops)
        reverse = add_reverse(ix,parent)
        prior_incidents = add_quality_evidence(ix,parent,final,baseline)
        coverage,modes,total = summarize(ix,baseline)
        scales = [dict(source=s,pool=p,operation_steps=n,operations=k) for s,p,n,k in db.execute("""
                   SELECT e.source,o.pool,o.end-o.start,count(*) FROM operation o JOIN episode e ON e.id=o.episode_id
                   WHERE o.pool IN ('D1','D2','D3','D4','D5') GROUP BY e.source,o.pool,o.end-o.start
                   ORDER BY e.source,o.pool,o.end-o.start""")]
        print("Commit new index",flush=True)
    assert not ix.failures, ix.failures[:10]
    smoke = verify_loader(out,ix,old_ops)
    old_unknown = Counter()
    for oid,d in old_labels.items():
        if d["expression"] == "UNKNOWN":
            old_unknown[d["source"]] += len(starts[oid])
    assert old_unknown == {"expert":7353,"cf":1497}
    write_csv(out/"01_各池监督与标签覆盖.csv",coverage)
    write_csv(out/"02_历史窗口Mode继承.csv",modes)
    write_csv(out/"03_物理窗口去重与标签覆盖.csv",total)
    write_csv(out/"04_已知实际异常与处置.csv",prior_incidents)
    write_csv(out/"05_多尺度段长.csv",scales)
    manifest = dict(version="v21-inherited-intent-v1",split="Train",training_started=False,formal_data_index=str(dest),
                    index_sha256=digest(dest),historical_counts=FROZEN_BASE_COUNTS,old_expression_unknown_path_restored=dict(old_unknown),
                    episode_counts=dict(Counter(x["source"] for x in episodes.values())),replay=reverse,
                    reverse_new_capture=0,supervision_lengths=list(LENGTHS),default_ready_length=16,
                    tail_policy="indexed real prefixes; separate existing Runtime admission state",
                    raw_proposals="local_proposal_span and raw_proposal_operation retain predecessor hypotheses",
                    physical_identity="(physical_episode_id, canonical_transition_start, valid_length)",
                    raw_expert_alias="historical_path in each expert archive record is the same physical trial; one Resync observation source",
                    path_contract={"points":32,"feature_dims":6,"coordinate_range":[-32,159],"normalization":127},
                    labels=["mode","mode_valid","path","path_valid","subtask","subtask_valid","object_id","object_mask"],
                    dataset_loader=f"{Path(__file__).resolve()}:InheritedWindows",
                    previous_files={"multiscale":str(parent/"manifest.json"),"portable":str(portable_root/"manifest.json"),
                                    "phase1_final":str(final/"manifest.json"),"reverse":str(parent/"reverse_pilot/verified_pools.json"),
                                    "reverse_long_candidates":str(portable_root/"reverse.jsonl.gz")},
                    actual_new_indexing_or_path_errors=len(ix.failures), prior_confirmed_physical_side_effects=len(prior_incidents))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    (out/"loader_smoke.json").write_text(json.dumps(smoke,ensure_ascii=False,indent=2)+"\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("portable",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.parent.resolve(),args.portable.resolve(),args.out.resolve()),ensure_ascii=False,indent=2))
