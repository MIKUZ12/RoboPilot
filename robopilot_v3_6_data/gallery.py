from visualize import *
import pandas as pd
def gallery():
 eps=pd.read_parquet(M/'episodes.parquet').set_index('episode_uid')
 w=pd.read_parquet(M/'windows.parquet')
 w=w[w.quality.isin(['Transition','Core'])]
 out=[];case=[]
 clean=pd.read_csv(O/'reports/clean_plans.csv')
 clean=clean[clean['size']>0].sort_values('size',ascending=False)
 for task,rows in w.groupby('task_name'):
  # Inspect the most complex effective guidance, then a middle and late example.
  sample=[]
  examples=clean[clean.task==task].drop_duplicates('object_id')
  for i in (0,len(rows)//2,4*len(rows)//5):
   bloc=rows.iloc[i:i+max(150,len(rows)//25)]
   n=bloc.left_segments+bloc.right_segments
   row=bloc.loc[n.idxmax()].to_dict() if not i else bloc.iloc[0].to_dict()
   if len(sample)<len(examples):
    ex=examples.iloc[len(sample)]
    row=rows[(rows.episode_uid==ex.uid)&(rows.t==ex['min'])].iloc[0].to_dict()
   uid=row['episode_uid'];t=row['t'];case.append(row)
   with h5py.File(eps.loc[uid].episode_path) as f:rgb=canvas(f,t)
   x=spatial(row);label=task+'  %d / %d'%(int(uid[-7:]),t)
   im=caption(overlay(rgb,x),label);sample.append(cv2.resize(im,(480,360),interpolation=cv2.INTER_AREA))
  out.append(cv2.resize(sample[0],(292,219),interpolation=cv2.INTER_AREA))
  Image.fromarray(np.hstack(sample)).save(OUT/('sample_'+task+'.jpg'),quality=95)
 Image.fromarray(np.vstack([np.hstack(out[i:i+5]) for i in range(0,len(out),5)])).save(OUT/'35_tasks.jpg',quality=94)
 pd.DataFrame(case).to_csv(OUT/'samples.csv',index=False)
if __name__=='__main__':gallery()
