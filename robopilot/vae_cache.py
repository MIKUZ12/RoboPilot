"""RoboDojo fixed-size window latents. The record offset is the native start t."""
from pathlib import Path
import os
import torch

ROOT = Path(__file__).resolve().parents[1]/'robopilot_v3_7_data/cache/wan22-step154000-384x320-bf16-b4'
SHAPE = (48,3,24,20)
RECORD_BYTES = 48*3*24*20*2
BATCH = 4

def read_latent(uid,t):
    path = ROOT/(uid+'.bf16')
    with path.open('rb',buffering=0) as f:
        b = os.pread(f.fileno(),RECORD_BYTES,t*RECORD_BYTES)
    if len(b)!=RECORD_BYTES:
        raise IOError(f'Short VAE record for {uid} t={t}')
    return torch.frombuffer(bytearray(b),dtype=torch.bfloat16).view(SHAPE)

class CachedPreprocessor:
    """Reuse OpenWAM prepare_inputs, swapping only the frozen TI2V video encode."""
    def __init__(self, native):
        self.native=native

    def __getattr__(self, name):
        return getattr(self.native,name)

    @torch.no_grad()
    def preprocess(self, *, frames, text, **kw):
        from openwam.model.video_backbone.wan.encode import encode_text
        bb=self.native.video_backbone
        z=torch.stack(frames).to(device=bb.device,dtype=bb.dtype)
        context,lens=encode_text(text,tokenizer=bb._tokenizer,text_encoder=bb.text_encoder,device=bb.device)
        return dict(input_latents=z,first_frame_latents=z[:,:,:1].clone(),context=context,
                    seq_lens=lens,height=384,width=320,num_frames=9,vace_context=None,
                    fuse_vae_embedding_in_latents=True,num_clean_prefix_frames=0,clip_feature=None,y=None)

    def prepare(self, samples):
        # Bypass the first-frame image transform, using the same causal z[0] as TI2V.
        rows=[dict(s,video=s['vae_latent'],first_frame_image=None) for s in samples]
        return type(self.native).prepare_inputs(self, rows)
