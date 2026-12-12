"""Load the GPT-2 reference and current RoPE training checkpoints."""

import torch


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    model_type = checkpoint.get("model_type")
    if model_type is None and "transformer.wpe.weight" in state:
        model_type = "gpt2"

    if model_type == "gpt2":
        from model import GPT, GPTConfig

        model = GPT(GPTConfig(**checkpoint["config"]))
    elif model_type == "rope":
        from model_rope import GPT_rope, GPTConfig

        model = GPT_rope(GPTConfig(**checkpoint["config"]))
    else:
        raise ValueError(f"Unsupported checkpoint model type {model_type!r} in {path}")

    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, checkpoint
