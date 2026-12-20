"""Use the upstream frozen text prefix optimization, guarded by distributed parity."""
import os
import torch
import torch.distributed as dist
from robopilot.model import RoboPilot
from robopilot.spatial import STATIC
from robopilot.vae_cache import CachedPreprocessor
from openwam.model.video_backbone.wan.encode import encode_text, TrainTextEmbedCache

class PrefixInputs(CachedPreprocessor):
    @torch.no_grad()
    def preprocess(self, *, frames, text, **kw):
        bb=self.native.video_backbone
        z=torch.stack(frames).to(device=bb.device,dtype=bb.dtype)
        # No persistent GPU text cache. The original encoder processes every batch.
        context,lens=encode_text(text,tokenizer=bb._tokenizer,text_encoder=bb.text_encoder,
                                 device=bb.device,cache=TrainTextEmbedCache(0))
        return dict(input_latents=z, first_frame_latents=z[:,:,:1].clone(),context=context,
                    seq_lens=lens,height=384,width=320,num_frames=9,vace_context=None,
                    fuse_vae_embedding_in_latents=True,num_clean_prefix_frames=0,clip_feature=None,y=None)

def equal(x,y):
    if torch.is_tensor(x):
        return torch.is_tensor(y) and x.dtype==y.dtype and torch.equal(x,y)
    if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return x==y

class RoboTwinTraining(RoboPilot):
    """Only override the batch preprocessor. Parameter names and model stay identical."""
    prefix_mode=None
    def prepare(self, samples):
        if self.prefix_mode is False or not self.training or 'vae_latent' not in samples[0]:
            return super().prepare(samples)
        from entity_dataset import collate
        assert self.mode=='joint' and not self.native.video_backbone.text_encoder.training
        os.environ['OPENWAM_TEXT_MISS_FAST']='1'
        fields=(*STATIC,'future_gpm_target','future_gpm_valid')
        inputs=PrefixInputs(self.native).prepare(samples)
        assert inputs['input_latents'].shape[1:]==(48,3,24,20)
        result=(inputs,collate([{k:s[k] for k in fields} for s in samples]))
        if self.prefix_mode is None:
            original=super().prepare(samples)
            status=torch.tensor(int(equal(original,result)),device=self.native.device)
            if dist.is_initialized():dist.all_reduce(status,op=dist.ReduceOp.MIN)
            self.prefix_mode=bool(status.item())
            if not self.prefix_mode:return original
        return result
