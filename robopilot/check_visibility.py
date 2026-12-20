"""Run the actual joint loss path twice with identical noise, varying only validity."""
from types import SimpleNamespace
import torch
from entity_dataset import EntityDataset, collate
from robopilot.model import RoboPilot
from robopilot.motion import MotionEncoder


def check():
    ds = EntityDataset()
    batch = collate([ds[i] for i in (0, 577, 2224, 72549)])
    inputs = dict(input_latents=torch.randn(4, 48, 3, 24, 20), actions=batch['action'],
                  first_frame_latents=torch.randn(4, 48, 1, 24, 20))
    scheduler = SimpleNamespace(timesteps=torch.arange(5), sigmas=torch.linspace(.1,.9,5),
                                add_noise=lambda a,n,s: (1-s)*a+s*n, training_target=lambda a,n:n-a)
    def mse(x,y,*args):
        return (x-y).square().mean()

    class Capture:
        mode = "joint"
        lambda_video = lambda_action = lambda_sep = 1.
        condition = RoboPilot.condition
        native = SimpleNamespace(device='cpu', action_scheduler=scheduler, video_scheduler=scheduler,
                                 _compute_video_loss=mse, _compute_action_loss=mse)
        encoder = MotionEncoder().eval()

        def predict(self, world, action, tv, ta, context, features):
            self.seen = (world, action, tv, ta, features)
            return torch.zeros_like(world), torch.zeros_like(action)

    probe = Capture()
    torch.manual_seed(350)
    first = RoboPilot.compute_loss(probe, inputs, batch)
    before = probe.seen
    torch.manual_seed(350)
    second = RoboPilot.compute_loss(probe, inputs, dict(batch, future_gpm_valid=torch.zeros_like(batch['future_gpm_valid'])))
    assert all(torch.equal(a,b) for a,b in zip(before,probe.seen))
    assert first["loss_sep"] == first["loss_gpm"] > 0 and second['loss_gpm'] == 0
    for k in ('loss_action','loss_video'):
        assert torch.equal(first[k],second[k])
    print("Visibility changed only SEP supervision. Identical world, action, timesteps and motion features.")


if __name__ == "__main__":
    with torch.no_grad():
        check()
