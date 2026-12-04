"""Publish immutable V0 results to the existing Team Root mirror."""

import argparse
import fcntl
from pathlib import Path
import sys

from idm_book_data import ROOT, write_json

sys.path.insert(0,str(ROOT/'code/watchdog'))
from storage_watchdog import Watchdog, read, save


def clean_completed_handoffs(out):
    log = 'temporary_checkpoint_cleanup.json'
    if (out / log).exists():
        return
    removed = []
    for receipt, prefix in (('local_4h20_handoff.json', 'fm_only'),
                            ('cuda_vae_handoff.json', 'before_cuda_vae')):
        handoff = read(out / receipt, None)
        if handoff is None:
            continue
        path = out / 'migration' / f"{prefix}_step_{int(handoff['resume_step']):04d}.pt"
        if path != Path(handoff['checkpoint']) or path.is_symlink() or not path.is_file():
            continue
        size = path.stat()
        path.unlink()
        removed.append(dict(path=str(path), bytes_freed=size.st_size if size.st_nlink == 1 else 0))
    write_json(log, dict(removed=removed, bytes_freed=sum(row['bytes_freed'] for row in removed)), out)


def publish(out,stage):
    config=read(ROOT/'code/watchdog/storage.json',None)
    # These exact files have already been sealed or fully published by the
    # experiment. General watchdog aging and eviction rules are unchanged.
    driver=Watchdog({**config,'minimum_age_hours':0,'max_minutes':10})
    frozen=out/'Val-v0-frozen'
    if stage=='seal':
        assert (frozen/'seal.json').is_file()
        files=sorted(frozen.glob('*.npz'))+[frozen/'manifest.json',frozen/'seal.json']
        assert len(files)==26
    else:
        assert (out/'val_closed_summary.json').is_file()
        files=[out/f'checkpoint_{s:04d}.pt' for s in (500,1000,1500,2000)]
        files.extend(out/n for n in ('train_summary.json','protocol.json','fm_curve.csv','fm_curve.png',
                                     'val_closed_summary.json','val_order_physical_audit.json','report.md'))
        files.extend(sorted(p for p in (out/'val_step2000').rglob('*') if p.is_file() and
                            p.name in ('real_dual_view.mp4','generated_dual_view.mp4','target_vs_executed.jpg',
                                       'trace.npz','blocks.json','contacts.json','metrics.json')))
        assert all(p.is_file() for p in files)
    receipt=[]
    with (driver.state/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        driver.catalog=read(driver.catalog_file,{})
        for file in files:
            key=file.relative_to(ROOT).as_posix()
            status=driver.archive(key)
            assert status in ('archived','catalogued'),(key,status)
            item=driver.catalog[key]
            receipt.append(dict(uri=driver.url+'/'+key,bytes=item['size'],sha256=item['sha256']))
        save(driver.catalog_file,driver.catalog)
    write_json(f'tos_archive_{stage}.json',dict(verified=receipt,evictions=0),out)
    if stage == 'final':
        clean_completed_handoffs(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    p.add_argument('stage',choices=('seal','final'))
    a=p.parse_args();publish(a.out.resolve(),a.stage)
