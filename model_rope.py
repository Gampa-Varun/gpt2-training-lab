"""Decoder with RoPE, RMSNorm, and squared ReLU."""

from dataclasses import asdict, dataclass
import inspect

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """
    @brief Hyperparameters of the RoPE decoder.

    @param block_size  Maximum sequence length (context window).
    @param vocab_size  Number of tokens in the vocabulary.
    @param n_layer     Number of transformer blocks.
    @param n_head      Number of attention heads per block.
    @param n_embd      Embedding / hidden dimension.
    @param normalize_embeddings  Apply RMS normalization to token embeddings.
    """
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    logit_softcap: float = 0.0
    normalize_embeddings: bool = False


class CausalSelfAttention(nn.Module):
    """
    @brief Multi-head causal self-attention.

    Each token attends only to itself and earlier tokens. Uses PyTorch's
    fused scaled_dot_product_attention (Flash Attention when available).
    """

    def __init__(self, config):
        """
        @brief Build the attention layers.
        @param config  GPTConfig with n_embd and n_head.
        """
        super().__init__()
        assert config.n_embd % config.n_head == 0
        head_size = config.n_embd // config.n_head
        assert head_size % 2 == 0

        # query, key and value projections for all heads, in one matmul
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

        # create the rotary positional embeddings (RoPE) matrix
        self.register_buffer("pos_emb", self._create_rotary_pos_emb(config.block_size, head_size))

        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def _create_rotary_pos_emb(self, block_size, head_size):
        """
        @brief Create the rotary positional embeddings (RoPE) matrix.

        @param block_size  Maximum sequence length (context window).
        @param head_size   Size of each attention head (n_embd // n_head).
        @return            Tensor of shape (block_size, head_size) with the RoPE cosine and sin of angles.
        """
        position_ids = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        # Compute the angles for each position and head dimension
        angles = position_ids / (10000 ** (torch.arange(0, head_size, 2, dtype=torch.float32) / head_size)) # shape: (block_size, head_size // 2)
        # Create the rotary embeddings
        sin_angles = torch.sin(angles) # head_size // 2
        cos_angles = torch.cos(angles)
        pos_emb = torch.zeros(block_size, head_size)
        pos_emb[:, 0::2] = sin_angles
        pos_emb[:, 1::2] = cos_angles
        return pos_emb

    def forward(self, x):
        """
        @brief Apply causal self-attention.
        @param x  Input of shape (B, T, C).
        @return   Output of shape (B, T, C).
        """
        B, T, C = x.size()

        # compute q, k, v and split heads: (B, T, C) -> (B, n_head, T, head_size)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Apply rotary positional embeddings (RoPE).
        pos_emb = self.pos_emb[:T].to(dtype=q.dtype)
        sin = pos_emb[:, 0::2]
        cos = pos_emb[:, 1::2]

        def rotate(x):
            even = x[..., 0::2]
            odd = x[..., 1::2]
            rotated_even = even * cos - odd * sin
            rotated_odd = even * sin + odd * cos
            return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)

        # Normalize each head without a learned scale before applying RoPE.
        q = rotate(F.rms_norm(q, (q.size(-1),), eps=1e-6))
        k = rotate(F.rms_norm(k, (k.size(-1),), eps=1e-6))

        # Flash Attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # merge heads back: (B, n_head, T, head_size) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    """
    @brief Position-wise feed-forward network with squared ReLU and 4x expansion.
    """

    def __init__(self, config):
        """
        @brief Build the MLP layers.
        @param config  GPTConfig with n_embd.
        """
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.relu_2 = nn.ReLU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        """
        @brief Apply the MLP.
        @param x  Input of shape (B, T, C).
        @return   Output of shape (B, T, C).
        """
        x = self.c_fc(x)
        x = self.relu_2(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """
    @brief One pre-RMSNorm block with attention and MLP residual branches.
    """

    def __init__(self, config):
        """
        @brief Build the block.
        @param config  GPTConfig.
        """
        super().__init__()
        self.ln_1 = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.RMSNorm(config.n_embd, eps=1e-6)
        self.mlp = MLP(config)

    def forward(self, x):
        """
        @brief Apply the block.
        @param x  Input of shape (B, T, C).
        @return   Output of shape (B, T, C).
        """
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT_rope(nn.Module):
    """
    @brief RoPE language model with untied token embeddings and output weights.
    """

    def __init__(self, config):
        """
        @brief Build the model and initialize its weights.
        @param config  GPTConfig.
        """
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embeddings
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.RMSNorm(config.n_embd, eps=1e-6),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        for block in self.transformer.h:
            for proj in (block.attn.c_proj, block.mlp.c_proj):
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)

    def _init_weights(self, module):
        """
        Initialize linear and embedding weights before zeroing residual projections.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        """
        @brief Run the model.
        @param idx      Token ids of shape (B, T).
        @param targets  Optional target token ids of shape (B, T).
        @return         (None, loss) with targets, otherwise (logits, None).
        """
        _, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"

        x = self.transformer.wte(idx)
        if self.config.normalize_embeddings:
            x = F.rms_norm(x, (self.config.n_embd,), eps=1e-6)

        # transformer blocks
        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        if self.config.logit_softcap > 0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits.float() / cap)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return None, loss

        return logits, None

    def configure_optimizers(
        self, weight_decay, learning_rate, betas, device_type, muon_lr, *, muon_weight_decay=None
    ):
        """
        @brief Use Muon for hidden matrices and AdamW for the remaining parameters.

        @param weight_decay   Weight decay for the decayed group.
        @param learning_rate  Initial learning rate.
        @param betas          AdamW (beta1, beta2).
        @param device_type    "cuda" or "cpu".
        @param muon_lr        Initial Muon learning rate.
        @param muon_weight_decay  Muon weight decay. Defaults to weight_decay.
        @return               The AdamW and Muon optimizers.
        """
        param_dict = {name: p for name, p in self.named_parameters() if p.requires_grad}

        embedding_params = [p for name, p in param_dict.items() if name == "transformer.wte.weight"]
        head_params = [p for name, p in param_dict.items() if name == "lm_head.weight"]
        vector_params = [p for p in param_dict.values() if p.ndim < 2]
        muon_params = [
            p for name, p in param_dict.items()
            if p.ndim == 2 and name not in {"transformer.wte.weight", "lm_head.weight"}
        ]

        optim_groups = [
            {"params": embedding_params, "weight_decay": 0.0, "lr_scale": 10.0},
            {"params": vector_params, "weight_decay": 0.0},
            {"params": head_params, "weight_decay": weight_decay},
        ]

        print(f"Number of Muon parameters: {sum(p.numel() for p in muon_params):,}")
        print(f"Number of AdamW parameters: {sum(p.numel() for group in optim_groups for p in group['params']):,}")

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        print(f"Fused AdamW available: {fused_available}, using fused: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)
        if muon_weight_decay is None:
            muon_weight_decay = weight_decay
        muon = torch.optim.Muon(muon_params, lr=muon_lr, weight_decay=muon_weight_decay)
        return optimizer, muon


# -----------------------------------------------------------------------------
# Checkpoints
# -----------------------------------------------------------------------------

def save_checkpoint(path, model, optimizer=None, **extra):
    """
    @brief Save a model (and optionally its optimizer) to a checkpoint file.

    The config is stored as a plain dict, so the file can be loaded from any
    script with torch.load(..., weights_only=True).

    @param path       Output .pt file.
    @param model      The (uncompiled) GPT model.
    @param optimizer  Optional optimizer whose state is saved too.
    @param extra      Any other values to store (step, val_loss, ...).
    """
    checkpoint = {
        "model": model.state_dict(),
        "config": asdict(model.config),
        "model_type": "rope",
        **extra,
    }
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_checkpoint(path, device="cpu"):
    """
    @brief Rebuild a GPT model from a checkpoint saved by save_checkpoint().
    @param path    The .pt checkpoint file.
    @param device  Device to put the model on.
    @return        (model in eval mode, the full checkpoint dict).
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = GPT_rope(GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint
