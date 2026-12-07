"""List the sealed V2.1 Train payload and configure a separate reproduction checkout."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import sqlite3
import sys


CONFIG = Path(__file__).resolve().parents[1] / "configs/wan_robomaster_v21_full_10000.json"
RELEASE = "experiments/v21-final-replay-labels-lXYU4juI"
RESYNC = "canonical-resync-expert-post-forward-v1"
SOURCE_PREFIXES = {
    "expert": ("experiments/v2-canonical-resync-3BqIvZAD/expert/",),
    "cf": ("experiments/wan-robomaster-canonical-65xMcyhM/cf/",),
    "reverse": ("experiments/v21-composable-3oMMrQPq/reverse_pilot/",
                "experiments/v21-final-eqpNvR3t/"),
}
SOURCE_COUNTS = Counter(expert=442, cf=3399, reverse=85)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_index(root, config):
    manifest_file = root / RELEASE / "dataset_manifest.json"
    manifest = json.loads(manifest_file.read_text())
    index = manifest_file.with_name("operations.sqlite")
    if (manifest["split"] != "Train" or manifest["sha256"] != config["sqlite_sha256"]
            or sha256(index) != manifest["sha256"]):
        raise ValueError("The frozen V2.1 Train index fingerprint does not match.")
    original_root = Path(manifest["data"]).parents[2]
    records = []
    counts = Counter()
    with sqlite3.connect(f"{index.as_uri()}?mode=ro", uri=True) as db:
        for row, source, raw in db.execute("SELECT id,source,record FROM episode ORDER BY id"):
            record = json.loads(raw)
            relative = Path(record["path"]).relative_to(original_root)
            if (".." in relative.parts or not relative.as_posix().startswith(SOURCE_PREFIXES[source])
                    or record["source"] != source or relative.suffix != ".h5"):
                raise ValueError(f"Unexpected indexed Train payload for episode row {row}")
            if source == "expert" and record.get("observation_contract") != RESYNC:
                raise ValueError(f"Expert episode row {row} requires an original HDF5 file")
            counts[source] += 1
            records.append((row, record, relative))
    if counts != SOURCE_COUNTS or len({r[2] for r in records}) != len(records):
        raise ValueError(f"Unexpected sealed episode coverage: {counts}")
    return manifest, index, records


def prepare(root, work, original_manifest, original_index, rows, config):
    for field in ("robot_pretrained", "architecture_descriptor", "proprio_stats"):
        config[field] = str(root / config[field])
    for field, expected in (
        ("robot_pretrained", config["robot_pretrained_sha256"]),
        ("architecture_descriptor", "ec529ea3d55d9a2633a10e148795b1724a242aa084c14d315a225bdeb2454d11"),
        ("proprio_stats", "59076fe73bf2311b62f70f47060c3829482af6cb63ca3f2df0289d886c441840"),
    ):
        if sha256(Path(config[field])) != expected:
            raise ValueError(f"Checksum mismatch: {field}")
    missing = [str(path) for _,_,path in rows if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Train payloads missing; first: {missing[0]}")
    assets = root / "ckpt/lingbot-va-base"
    for member in ("vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                   "text_encoder/config.json", "text_encoder/model.safetensors.index.json",
                   "tokenizer/tokenizer.json", "tokenizer/spiece.model"):
        if not (assets / member).is_file():
            raise FileNotFoundError(assets / member)
    shards = json.loads((assets / "text_encoder/model.safetensors.index.json").read_text())["weight_map"]
    for shard in set(shards.values()):
        if not (assets / "text_encoder" / shard).is_file():
            raise FileNotFoundError(assets / "text_encoder" / shard)

    work.mkdir(parents=True)
    index, manifest = original_index, dict(original_manifest)
    if any(str(root / path) != record["path"] for _,record,path in rows):
        index = work / "operations.sqlite"
        shutil.copyfile(original_index,index)
        with sqlite3.connect(index) as db:
            db.executemany("UPDATE episode SET record=? WHERE id=?",
                           ((json.dumps(dict(record,path=str(root / path))), row)
                            for row,record,path in rows))
        manifest.update(source_sha256=original_manifest["sha256"], sha256=sha256(index))
    manifest["data"] = str(index)
    manifest_path = work / "dataset_manifest.json"
    config.update(manifest=str(manifest_path), sqlite_sha256=manifest["sha256"])
    # JSON is a YAML subset and is accepted by both configuration loaders.
    (work / "openwam-paths.yaml").write_text(json.dumps(
        {"paths":{"models":{"lingbot_va_base":str(assets)}}},indent=2)+"\n")
    libero_root = root / "code/LIBERO/libero/libero"
    libero = work / "libero"
    libero.mkdir()
    (libero / "config.yaml").write_text(json.dumps(dict(benchmark_root=str(libero_root),
        bddl_files=str(libero_root/"bddl_files"), init_states=str(libero_root/"init_files"),
        datasets=str(root/"dataset"), assets=str(libero_root/"assets")),indent=2)+"\n")
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    resolved = work / "resolved_config.json"
    resolved.write_text(json.dumps(config,indent=2)+"\n")
    print(resolved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project_root",type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--files",action="store_true",help="print the exact relative Train files for rsync")
    group.add_argument("--prepare",type=Path,metavar="NEW_SETUP_DIR")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = json.loads(CONFIG.read_text())
    manifest,index,rows = read_index(root,config)
    if args.files:
        paths = {f"{RELEASE}/dataset_manifest.json", f"{RELEASE}/operations.sqlite",
                 config["proprio_stats"], *(path.as_posix() for _,_,path in rows)}
        print("\n".join(sorted(paths)))
        print(f"{len(rows)} Train payloads, {len(paths)} files",file=sys.stderr)
    else:
        prepare(root,args.prepare.resolve(),manifest,index,rows,config)
