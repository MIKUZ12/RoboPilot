"""Geometry, routing and weighted loss assertions without model training."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
import torch
from wan_v2_spatial import SpatialIntent,Intent,path_features,region_masks,video_fm,sigma_nodes
from wan_v2_batch import Windows
from PIL import Image,ImageDraw


def check(out):
    torch.manual_seed(173)
    zero=path_features([[17,22],[17,22]])
    assert np.isfinite(zero).all() and (zero[:,2:5]==0).all()
    a=path_features([[0,10],[10,10],[20,10]])
    b=path_features([[0,10],[5,10],[5,10],[20,10]])
    np.testing.assert_allclose(a,b,atol=1e-6)
    g=SpatialIntent(np.zeros(8),np.ones(8))
    c=Intent(torch.from_numpy(np.stack([a,b])),torch.ones(2,1,128,128),torch.eye(2),torch.randn(2,8),
             torch.randn(2,2,2),torch.ones(2,2))
    h=torch.randn(2,160,3072)
    with torch.no_grad():
        encoded=g(c)
        assert encoded[0].shape==(2,33,128) and not torch.equal(g.type_emb.weight[0],g.type_emb.weight[1])
        for layer in g.layers:
            assert torch.equal(layer(h,encoded),h)
            for head in ('path','obj','grip','state'):
                output=getattr(layer,head);output.bias.fill_(1.)
                delta=(layer(h,encoded)-h).reshape(2,5,4,8,3072)
                assert not delta[:,0].any()
                for wrist in [False,True]:
                    target=head=='state' or (head=='grip')==wrist
                    region=delta[:,1:,:,4:] if wrist else delta[:,1:,:,:4]
                    torch.testing.assert_close(region,torch.full_like(region,float(target)))
                output.bias.zero_()
        layer=g.layers[0];torch.nn.init.normal_(layer.path.weight,std=.001)
        changed=c.path.clone();changed[1]=0
        swapped=g(Intent(changed,c.mask,c.grip,c.state,c.keypoints,c.valid))
        before=layer(h,encoded);after=layer(h,swapped)
        assert torch.equal(before[0],after[0]) and not torch.equal(before[1],after[1])
    arm=torch.zeros(2,17,128,128,dtype=torch.bool);obj=arm.clone()
    arm[:,1:,32,32]=True;obj[0,:,32,33]=True
    motion,interaction=region_masks(arm,obj)
    assert motion.sum()>0 and interaction[0].any() and not interaction[1].any()
    valid=torch.ones(2,4,8,16,dtype=torch.bool);valid[:,:,-1]=False
    target=torch.zeros(2,48,4,8,16);pred=target.clone()
    pred[:,:,:,:,8:]=2;pred[:,:,:,-1]=100
    value,stats=video_fm(pred,target,torch.ones(2,4),motion,interaction,valid)
    expected=[]
    for i in range(2):
        original=np.ones((4,8,16));original[:,:,:8]=np.where(interaction[i],3,np.where(motion[i],2,1))
        original[:,:,8:]=1.5
        w=original[valid[i].numpy()]
        error=pred[i,0].numpy()[valid[i].numpy()]**2
        expected.append(np.average(error,weights=w))
    np.testing.assert_allclose(float(value),np.mean(expected),rtol=1e-5)
    np.testing.assert_allclose(stats['weight_sum'].item(),valid.sum().item(),rtol=1e-5)
    windows=Windows(out);entries=windows.draw(1,0);seen=[]
    for entry in entries:
        views,fields,actions,arm,obj,meta=windows.load(entry)
        assert all(v.shape==(17,128,128,3) for v in views) and actions.shape==(16,7)
        seen.append(meta)
    assert Counter(m['source'] for m in seen)=={'cf':3,'expert':5}
    image=Image.new('RGB',(3*256,3*155));draw=ImageDraw.Draw(image)
    fixed=[]
    for j,(src,typ) in enumerate([('cf','Pick'),('expert','Place'),('cf','Free Motion')]):
        op=max(windows.pool[src,typ], key=lambda op:len(op['starts']))
        seed=[173,1,op['row'],op['start']]
        paths=[]
        for k,t in enumerate(np.array_split(op['starts'],3)):
            views,fields,_,_,_,meta=windows.load((op,int(t[0]),seed))
            paths.append(fields[0])
            panel=Image.fromarray(np.concatenate([v[0] for v in views],axis=1));pdraw=ImageDraw.Draw(panel)
            pdraw.line(list(map(tuple,fields[0][:,:2]*127)),fill='cyan',width=2)
            x=k*256;y=j*155;image.paste(panel,(x,y+22));draw.text((x,y),f"{src} {typ} id={op['episode']} obs={t[0]}")
            fixed.append(meta)
        assert all(np.array_equal(paths[0],p) for p in paths[1:])
    image.save(out/'train_multichunk_sketches.jpg')
    (out/'component_contracts.json').write_text(json.dumps(dict(branch_layers=15,path_and_geometry=[32,1],batch=seen,
             multiple_windows=fixed,manual_loss=float(np.mean(expected)),actual_loss=float(value),
             prefix_sigma=sigma_nodes()[1][:3].tolist()),indent=2))


if __name__=='__main__':check(Path(sys.argv[1]))
