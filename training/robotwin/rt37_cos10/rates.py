"""Absolute optimizer-step schedule. Full warmup and decay are shared by three groups.
All rates refer to the step being applied, including at a ZeRO resume boundary.
"""
from math import cos, pi, isclose, isfinite

NAMES = ('base_with_encoder', 'motion_injector', 'sep_projections')
KEYS = ('lr', 'injector_lr', 'sep_lr')

class GroupRates:
    def __init__(self, training, steps):
        self.total = int(training['epochs']) * steps
        self.warmup = int(self.total * float(training['warmup_ratio']))
        self.floor = float(training['lr_min_ratio'])
        self.peaks = tuple(float(training[k]) for k in KEYS)
        if training['lr_scheduler'] != 'warmup_cosine' or not 0 < self.warmup < self.total:
            raise ValueError('Invalid warmup length')
        a,b,c = self.peaks
        if not (0 < a < c < b and 0 < self.floor <= 1 and all(isfinite(v) for v in self.peaks)):
            raise ValueError('Invalid learning-rate configuration')
    def factor(self, step):
        if not 1 <= step <= self.total:
            raise ValueError('Use 1-based completed updates plus one within the planned run')
        if step <= self.warmup:
            return step / self.warmup
        phase = (step-self.warmup)/(self.total-self.warmup)
        return self.floor + (1.-self.floor)*.5*(1.+cos(pi*phase))
    def rates(self, step):
        f = self.factor(step)
        return [v*f for v in self.peaks]
    def apply(self, optimizer, step):
        if len(optimizer.param_groups) != len(NAMES):
            raise RuntimeError('Unexpected number of ZeRO optimizer groups')
        rates = self.rates(step)
        for g,rate in zip(optimizer.param_groups, rates):
            g['lr'] = rate
        return rates
    def verify(self, optimizer, step):
        actual = [float(g['lr']) for g in optimizer.param_groups]
        if len(actual) != 3 or any(not isclose(a,b,rel_tol=1.e-12,abs_tol=0.) for a,b in zip(self.rates(step),actual)):
            raise RuntimeError('Scheduler and AdamW disagree at update '+str(step))
        return actual
    def meta(self):
        return dict(name='warmup_cosine',groups=list(NAMES),total=self.total,warmup=self.warmup,
                    floor=self.floor,peaks=list(self.peaks),first=self.rates(1),last=self.rates(self.total),
                    convention='1-based optimizer updates, warmup through peak, last update at individual floor')
