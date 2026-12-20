"""Log only changes of native counters, without calling predicates or supplying values to the policy."""
from pathlib import Path
import os,json
def attach():
    from env.reward_manager.reward_manager import RewardManager
    if getattr(RewardManager.step,'_passive_audit',False):return
    real=RewardManager.step
    last=None
    events=[]
    path=Path(os.environ['H20_OUT'])/'score_trace.json'
    def observe(self,*a,**kw):
        nonlocal last
        result=real(self,*a,**kw)
        if self.env is not None and hasattr(self.env,'take_action_cnt'):
            report=self.score_meta[0]
            snapshot=dict(mode=report['mode'],reached=int(self.score_completed_count[0]),
                credited=int(report.get('reported_count',self.score_completed_count[0])),
                paired=[round(float(x),5) for x in self.score_achieved[0]],
                remaining=len(self.check_list[0]),
                violations=[n for n,(_,allowed,seen) in enumerate(self.query_list[0]) if seen>allowed])
            if snapshot!=last:
                events.append(dict(control=int(self.env.take_action_cnt[0]),**snapshot))
                last=snapshot
                temporary=path.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(events=events),indent=2))
                temporary.replace(path)
        return result
    observe._passive_audit=True
    RewardManager.step=observe
