"""Check changed instructions against the actual Loader. Build an offline comparison."""
from preview import *
import pandas as pd
import base64
from collections import Counter
D=REVIEWED/'reports'
def has_object(w):
 return (w.left_entity=='OBJECT')|(w.right_entity=='OBJECT')|(w.left_segments==2)|(w.right_segments==2)
def coverage(old,new):
 assert old[['episode_uid','t']].equals(new[['episode_uid','t']])
 a,b=has_object(old),has_object(new)
 x,y=[d.quality.isin(['Core','Transition']) for d in [old,new]]
 assert (y==((new.left_plan_id>0)|(new.right_plan_id>0))).all()
 out=pd.DataFrame(dict(windows=1,old_guided=x,guided=y,guided_gain=y&~x,guided_loss=x&~y,
                       old_object=a,object=b,object_gain=b&~a,object_loss=a&~b,loss_still_guided=a&~b&y))
 out=out.groupby(new.task_name).sum()
 out.to_csv(D/'coverage.csv')
 return dict(tasks=len(out),episodes=new.episode_uid.nunique(),changed_episodes=new[new.reviewed].episode_uid.nunique(),
             quality=new.quality.value_counts().to_dict(),totals=out.sum().to_dict())

def check():
 ds=ReviewedDataset()
 old=pd.read_parquet(PHYSICAL/'manifests/windows.parquet');new=pd.read_parquet(REVIEWED/'manifests/windows.parquet')
 result=coverage(old,new);print(result,flush=True)
 train_idx=ds.table.select(['episode_uid','t']).to_pandas().groupby('episode_uid').indices
 groups=new.groupby('episode_uid').indices
 eps=pd.read_parquet(PHYSICAL/'manifests/episodes.parquet').set_index('episode_uid')
 report=pd.read_csv(D/'decisions.csv',keep_default_na=False)
 eef_t=pd.read_csv(PHYSICAL/'reports/scan/candidate_review.csv').set_index('image').eef_t.to_dict()
 tests=Counter();native=set();cards=[]
 for uid,rows in report.groupby('uid',sort=False):
  group=groups[uid];w=new.iloc[group];hist=old.iloc[group]
  phy,rev=bool(w.physical.iloc[0]),bool(w.reviewed.iloc[0])
  sc=side(uid,phy,rev);seq=spec(uid,phy,rev)
  with h5py.File(eps.loc[uid].episode_path) as f:
   for r in rows.itertuples():
    arm=r.arm;i=arms.index(arm);k=arm+'_';mid=(r.lo+r.hi)//2
    target=int(eef_t.get('visualizations/'+r.case+'.jpg',mid))
    if r.new_ids:
     ids=[int(z) for z in r.new_ids.split('/')]
     now=w[k+'plan_id'].isin(ids).to_numpy()
     assert now.sum()==int(float(r.issued))
     for pid in ids:
      s=seq[pid-1];assert s['arm']==arm and s['sid']==r.new_sid and s['id']==pid
      proxy=r.status=='proxy'
      assert (s['kind']=='OBJECT')==proxy
      if proxy:
       assert s['reference']==r.effect and s['ref_start']==s['lo']
       x,v=curve(sc.pm,s);assert v.all() and np.isfinite(x).all()
       assert sc.mask(r.effect,s['lo']).any()
      else:assert not s['reference']
      idx=np.flatnonzero(w[k+'plan_id'].to_numpy()==pid)
      if not len(idx):tests['unissued_segments']+=1;continue
      tests['issued_'+r.status]+=1
      last=None
      for t in np.unique([idx[0],idx[len(idx)//2],idx[-1]]):
       q=w.iloc[t].to_dict();inp=spatial(q)
       assert q[k+'segments']==1 and q[k+'goal']==s['hi'] and s['lo']<=q[k+'issue']<=t<q[k+'until']
       assert inp['entity_types'][i,0]==(2 if proxy else 1)
       assert inp['reference_present'][i,0]==proxy
       current=(inp['entity_plans'][i,0],inp['reference_entities'][i,0])
       if last is not None:assert all(np.array_equal(u,v) for u,v in zip(current,last))
       last=current
       target_map=inp['future_gpm_target'];valid=inp['future_gpm_valid']
       assert np.isfinite(target_map).all() and not target_map[~valid].any() and not valid[...,32:,:].any()
       for b,h in enumerate(cfg['anchors']):
        at=int(t+h)
        assert valid[b,i,0].any()==(at<sc.n and at<=max(s['hi'],q[k+'until']-1))
        observed=at<sc.n and ((at<=s['hi'] and sc.mask(r.effect,at) is not None) if proxy else bool(sc.pv[arm][at]))
        assert valid[b,i,-1].any()==observed
       tests['spatial_samples']+=1
       key=(r.task,s['source'])
       if key not in native and uid in train_idx:
        sample=ds[int(train_idx[uid][t])]
        assert torch.equal(sample['entity_types'],torch.from_numpy(inp['entity_types']))
        reader,lookup=task_reader(r.task)
        raw=reader._build_sample(lookup[uid.split('__')[-1]],int(t))
        for name in NATIVE:
         if torch.is_tensor(sample[name]):assert torch.equal(sample[name],raw[name]),name
         elif name=='video':assert all(np.array_equal(a,b) for a,b in zip(sample[name],raw[name],strict=True))
         else:assert np.array_equal(sample[name],raw[name]),name
        assert tuple(sample['action'].shape)==(32,80)
        native.add(key);tests['native_rows']+=1
     if now.any():
      ix=np.flatnonzero(now);target=int(ix[np.argmin(abs(ix-target))])
    target=min(len(w)-1,target)
    rgb=canvas(f,target);panels=[]
    for name,table in [('Before',hist),('Reviewed',w)]:
     q=table.iloc[target].to_dict()
     mode='+'.join(s['kind'] for s in list(issued(q))[i]) or 'OFF'
     img=caption(overlay(rgb,spatial(q)),f'{name}   {arm}   {mode}   f{target}')
     panels.append(img)
    img=np.hstack(panels)
    ok,buf=cv2.imencode('.jpg',cv2.cvtColor(img,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,87]);assert ok
    data=base64.b64encode(buf).decode()
    title=f'{r.task} · {int(uid[-7:])} · {r.arm} · {r.lo}–{r.hi} · {r.status} · {r.proxy if r.status=="proxy" else r.reason} · {r.case}'
    cards.append(dict(title=title,task=r.task,status=r.status,data=data))
 assert len(cards)==len(report)
 result.update(checks=dict(tests),cases=len(cards),native_tasks=len(set(t for t,_ in native)))
 (D/'summary.json').write_text(json.dumps(result,indent=2))
 page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>RoboPilot V3.6 | 夹持复核</title>
 <style>body{max-width:1150px;margin:auto;background:#101b26;color:#edf3f7;font:17px system-ui;padding:15px}
 button,select{font:inherit;padding:6px;margin-right:10px}img{width:100%}p{color:#b0c7db}b{color:#73ec9d}</style>
 <h2>V3.6　夹持标注复核</h2>
 <p>左图为修改前，右图为复核版。同帧展示实际 Loader 输入。<b>绿色为物体</b>，青色和橙色分别为左右手 EEF，轮廓取发令帧。OFF 表示此时该臂未下发计划。单帧仅用于查看路径。</p>
 <select id="task"><option value="">全部任务</option></select><select id="status"><option value="">全部结论</option>
 <option value="proxy">夹持代理</option><option value="eef_fallback">回退至 EEF 候选</option><option value="unchanged">保留原标注</option></select>
 <button id="back">上一页</button><button id="next">下一页</button><span id="count"></span><main></main>
 <script>const cases=DATA;let p=0;const find=s=>document.querySelector(s),task=find('#task'),statusBox=find('#status');
 for(const s of [...new Set(cases.map(c=>c.task))].sort())task.add(new Option(s,s));
 function draw(){let a=cases.filter(c=>(!task.value||c.task===task.value)&&(!statusBox.value||c.status===statusBox.value));
 find('main').replaceChildren();find('#count').textContent=a.length+' 条 · '+(p+1)+' / '+Math.max(1,Math.ceil(a.length/4));
 for(const c of a.slice(4*p,4*p+4)){let h=document.createElement('h4');h.textContent=c.title;let im=new Image();im.src='data:image/jpeg;base64,'+c.data;find('main').append(h,im)}
 find('#back').disabled=p===0;find('#next').disabled=4*p+4>=a.length}
 task.onchange=statusBox.onchange=()=>{p=0;draw()};find('#next').onclick=()=>{p++;draw()};find('#back').onclick=()=>{p--;draw()};draw()</script></html>"""
 (D/'index.html').write_text(page.replace('DATA',json.dumps(cards,ensure_ascii=False)))
 print(result)
if __name__=='__main__':check()
