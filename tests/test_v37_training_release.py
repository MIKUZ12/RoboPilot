"""Validate the released settings against the actual optimizer trace, CPU only."""
from pathlib import Path
import json, csv, math, sys, unittest
import yaml

ROOT = Path(__file__).resolve().parents[1]
T = ROOT/'training'
sys.path.insert(0,str(T/'robotwin'))
from rt37_cos10.rates import GroupRates

class TestTrainingRelease(unittest.TestCase):
    def test_schedule(self):
        record=json.loads((T/'records/robotwin_10ep.json').read_text())
        config=yaml.safe_load((T/'robotwin/rt37_cos10/train.yaml').read_text())
        self.assertEqual(config,record['config'])
        self.assertEqual(sum(record['group_sizes'].values()),6046344832)
        schedule=GroupRates(config['training'],record['steps_per_epoch'])
        self.assertEqual(schedule.warmup,2147)
        self.assertEqual(schedule.total,42950)
        self.assertEqual(config['training']['batch']*record['ranks'],128)
        self.assertEqual(schedule.rates(2147),[.0001,.0005,.0002])
        with (T/'records/robotwin_10ep.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),2161)
        last=0
        for row in rows:
            step=int(row['step'])
            self.assertGreater(step,last)
            last=step
            for k,rate in zip(('base_lr','injector_lr','sep_lr'),schedule.rates(step)):
                self.assertTrue(math.isclose(rate,float(row[k]),rel_tol=1.e-10),(step,k))
        self.assertEqual(last,schedule.total)

    def test_resume(self):
        cfg=yaml.safe_load((T/'robodojo/cf37_recovery/train.yaml').read_text())
        inputs=json.loads((T/'robodojo/cf37_recovery/input.json').read_text())
        self.assertEqual(len(inputs),25)
        self.assertEqual(sum('optim_states' in k for k in inputs),24)
        self.assertTrue(cfg['preencoded'])
        self.assertEqual(cfg['training']['batch']*24,96)
        self.assertEqual(cfg['training']['mixed_start'],40000)
        self.assertEqual(cfg['training']['max_steps'],193340)
        with (T/'records/robodojo.csv').open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(int(rows[-1]['step']),cfg['training']['max_steps'])
        self.assertEqual({r['dataset'] for r in rows},{'v3.7','v3.7-cf'})

    def test_weight_records(self):
        weights=json.loads((T/'records/weights.json').read_text())
        self.assertEqual(len({x['sha256'] for x in weights.values()}),3)
        self.assertEqual(weights['robotwin_10ep']['step'],42950)
        self.assertEqual(weights['robodojo_mixed']['step'],193340)
        for x in weights.values():
            self.assertEqual(x['size'],12092904896)
            self.assertRegex(x['sha256'],r'^[a-f0-9]{64}$')


if __name__ == '__main__':
    unittest.main()
