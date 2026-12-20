"""Collect evidence on actual ZeRO-2 updates without stepping a second optimizer."""
import torch
import torch.distributed as dist


def max_all(values):
    data = torch.stack([v.detach().float() for v in values.values()])
    dist.all_reduce(data, op=dist.ReduceOp.MAX)
    if not data.isfinite().all():
        raise FloatingPointError("Nonfinite startup measurement")
    return dict(zip(values, data.tolist()))


class Startup:
    def __init__(self, model):
        enc = model.encoder
        self.grads = {}
        self.handles = []
        def register(name, param, select=lambda x: x):
            def record(grad):
                self.grads[name] = select(grad.detach()).float().norm()
            self.handles.append(param.register_hook(record))
        register('motion_path', enc.path_cnn[0].weight, lambda g: g[:, 0])
        register('reference_mask_cnn', enc.path_cnn[0].weight, lambda g: g[:, 1])
        register('reference_fusion', enc.shared_ref.weight)
        register('ordered_points', enc.order.weight)
        register('spatial_fusion', enc.attn.in_proj_weight)
        register('injector', model.injector.projections[0].weight)
        dit = model.native.video_backbone.dit
        from .model import sep_parameters
        self.sep = sep_parameters(dit)
        self.slices = {
            'injector': model.injector.projections[0].weight,
            'in': self.sep[0] if self.sep else dit.patch_embedding.weight,
            'out': self.sep[1] if self.sep else dit.head.head.weight,
        }
        self.before = self.values()
        self.frozen = [p for m in (model.native.video_backbone.vae, model.native.video_backbone.text_encoder)
                       for p in m.parameters()]
        self.versions = [p._version for p in self.frozen]

    def values(self):
        w = self.slices
        return dict(injector=w['injector'].detach().clone(),
                    gpm_in=(w['in'] if self.sep else w['in'][:, 48:]).detach().clone(),
                    gpm_out=(w['out'] if self.sep else w['out'].unflatten(0, (4, 92))[:, 48:]).detach().clone())

    def verify(self, step):
        if any(p.requires_grad or p.grad is not None or p._version != v
               for p, v in zip(self.frozen, self.versions)):
            raise RuntimeError("Frozen VAE/text parameters changed")
        grads = max_all(self.grads)
        new = self.values()
        change = max_all({k:(v-self.before[k]).float().norm() for k,v in new.items()})
        self.before = new
        self.grads.clear()
        if step <= 2 and min(change.values()) <= 0:
            raise RuntimeError(f"Projection did not update: {change}")
        if step == 2 and min(grads.values()) <= 0:
            raise RuntimeError(f"Missing gradient after first update: {grads}")
        return dict(gradient_norm_max=grads, parameter_delta_norm_max=change, frozen=True)

    def close(self):
        for handle in self.handles:
            handle.remove()


def save_checkpoint(engine, directory):
    step = engine.global_steps
    tag = f"step_{step:06d}"
    engine.save_checkpoint(str(directory), tag=tag, client_state={'completed_updates':step})
    dist.barrier()
    return tag


def restore(engine, directory, tag):
    path, state = engine.load_checkpoint(str(directory), tag=tag, load_optimizer_states=True)
    if not path or engine.global_steps != state["completed_updates"]:
        raise RuntimeError("Checkpoint step was not restored")
    steps = [int(s["step"]) for s in engine.optimizer.optimizer.state.values() if "step" in s]
    if not steps or min(steps) != engine.global_steps or max(steps) != engine.global_steps:
        raise RuntimeError(f"Adam state mismatch {steps}")
    dist.barrier()
    return engine.global_steps
