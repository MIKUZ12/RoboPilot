"""Check that the frozen action consumer can read the two recorded CF outcomes."""
import json
import numpy as np
from idm_book_policy import FrozenIDM
from idm_book_data import write_json
from vta_tracks_data import OUT,Tracks,cos


def main():
    db=Tracks();idm=FrozenIDM();rows=[]
    for pair in json.loads((OUT/'panel.json').read_text())['pairs']:
        pred=[];gt=[]
        for ep in pair['ids']:
            q,act,views=db.clip('cf',pair['task'],ep,0)
            z=idm.encode({k:v[0,::-1] for k,v in views.items()},{k:v[1:,::-1] for k,v in views.items()})
            pred.append(idm.infer(z,q[0],'A')[:,:3].sum(0));gt.append(act[:,:3].sum(0))
        d=pred[0]-pred[1];target=gt[0]-gt[1]
        ratio=float(d@target/(target@target));direction=cos(d,target)
        own=[cos(a,b) for a,b in zip(pred,gt,strict=True)]
        crossed=[cos(a,b) for a,b in zip(pred,gt[::-1],strict=True)]
        rows.append(dict(context=pair['context'],ratio=ratio,cos=direction,own=own,crossed=crossed,
                         follow=bool(ratio>=.25 and direction>=.5 and np.all(np.array(own)>crossed))))
    write_json('gt_oracle.json',rows,OUT);db.close()


if __name__=='__main__':main()
