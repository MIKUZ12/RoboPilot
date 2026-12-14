"""Load the unmodified self-contained OpenWAM-α foundation before surgery."""
from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
import torch


def load_native(path, device="cuda", dtype=torch.bfloat16, checkpointing=True):
    _, native, config = build_architecture_from_ckpt_dir(str(path), weights_required=True)
    arch = config.model.architecture
    if (arch.framework, arch.variant, arch.attention_mask_mode, arch.video_attention_mask_mode,
            arch.action_dim, config.model.video_backbone.name) != (
            "dual_system", "joint_self_attn", "mutual", "first_frame_causal", 80, "wan22_ti2v_5b"):
        raise ValueError("Expected OpenWAM-α with Wan2.2 TI2V, mutual joint MoT and unified actions")
    native.set_dtype_device(dtype, torch.device(device))
    native.freeze_modules(["video_backbone.vae", "video_backbone.text_encoder"])
    native.set_training_runtime(use_gradient_checkpointing=checkpointing)
    native.init_training_schedulers()
    return native.eval()


def load_run(directory, device="cuda"):
    """Overlay a completed run's trainable tensors on the matching Foundation."""
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from .model import RoboPilot
    directory = Path(directory)
    config = json.loads((directory / "run.json").read_text())["config"]
    native = load_native(config["foundation"], device=device, checkpointing=False)
    model = RoboPilot(native, **config["model"])
    state = load_file(str(directory / "robopilot.safetensors"))
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if state.keys() != expected:
        raise ValueError(f"Incorrect trainable weights: {expected.symmetric_difference(state)}")
    model.load_state_dict(state, strict=False)
    return model.eval()
