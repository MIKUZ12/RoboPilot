"""Loader ceiling in the active shared filesystem. No GPUs or optimizer."""
import time,random,yaml,numpy as np,torch,json,resource
from torch.utils.data import DataLoader
from .train import as_list
from .fast import TrainingRows,WindowSampler,D
def main():
    torch.manual_seed(350)
    lim=resource.getrlimit(resource.RLIMIT_NOFILE)
    if lim[0]<32768:resource.setrlimit(resource.RLIMIT_NOFILE,(lim[1],lim[1]))
    q=yaml.safe_load((D/'train.yaml').read_text())
    ds=TrainingRows()
    it=iter(DataLoader(ds,sampler=WindowSampler(ds,q['sampling'],0,16,128,350),batch_size=128,drop_last=True,
                    num_workers=2,collate_fn=as_list,persistent_workers=True,multiprocessing_context='spawn'))
    laps=[];sizes=[]
    for j in range(21):
        st=time.perf_counter();a=next(it)
        dt=time.perf_counter()-st
        size=sum(v.numel()*v.element_size() for r in a for v in r.values() if isinstance(v,torch.Tensor))
        assert len(a)==128
        laps.append(dt);sizes.append(size)
        del a
    result=dict(batch=128,workers=2,microbatches=len(laps)-1,start=laps[0],mean=np.mean(laps[1:]),median=np.median(laps[1:]),
                average_payload_mib=np.mean(sizes[1:])/2**20,p90=np.quantile(laps[1:],.90),laps=laps)
    print({k:v for k,v in result.items() if k!='laps'},flush=True)
    (D/'reports/timing/loader.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
