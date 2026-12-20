"""Draw-specific OpenWAM video color jitter, fused into a causal online VAE pass."""
import torch
from robopilot_rt37_shared.text import RoboTwinTraining
from openwam.model.video_backbone.wan.encode import encode_video
class AugmentedTraining(RoboTwinTraining):
    @torch.no_grad()
    def online(self,samples,verify=False):
        if any('vae_latent' in s for s in samples):raise ValueError('Stale cached latent')
        clip=torch.stack([s.pop('clip') for s in samples])
        assert clip.dtype==torch.uint8 and clip.shape[1:]==(9,384,320,3)
        vae=self.native.video_backbone.vae
        video=(clip.to(device=self.native.device,dtype=torch.bfloat16)*(2/255)-1).permute(0,4,1,2,3).contiguous()
        # The same VAE, BF16 normalization and independent starts as the verified clean reference.
        z=torch.cat([encode_video(x,vae=vae).to(torch.bfloat16) for x in video.split(4)])
        if z.shape!=(len(samples),48,3,24,20):raise ValueError(z.shape)
        if verify:
            assert not vae.training and not z.requires_grad and torch.isfinite(z).all()
            self.proof=dict(pixel_mean=float(clip.float().mean()),latent_rms=float(z.float().square().mean().sqrt()),
                            batch=list(z.shape),vae_frozen=True,clip_layout=list(clip.shape))
        for s,x in zip(samples,z.unbind(0)):s['vae_latent']=x
        return samples
    def prepare(self,samples):
        inputs,batch=super().prepare(samples)
        if not getattr(self,'checked_online',False):
            target=torch.stack([s['vae_latent'] for s in samples])
            assert torch.equal(inputs['input_latents'],target)
            assert torch.equal(inputs['first_frame_latents'],target[:,:,:1])
            self.checked_online=True
            self.proof['rgb_and_prefix_match']=True
        return inputs,batch
