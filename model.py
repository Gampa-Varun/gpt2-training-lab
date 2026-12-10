"""
@file model.py
@brief GPT-2 model definition, shared by training and evaluation scripts.

Follows Andrej Karpathy's "Let's reproduce GPT-2 (124M)". Import from here
instead of copying the classes, so that checkpoints always match the model:

    from model import GPT, GPTConfig, load_checkpoint
"""

from dataclasses import asdict, dataclass
import inspect

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """
    @brief Hyperparameters of the GPT model (defaults are GPT-2 124M).

    @param block_size  Maximum sequence length (context window).
    @param vocab_size  Number of tokens in the vocabulary.
    @param n_layer     Number of transformer blocks.
    @param n_head      Number of attention heads per block.
    @param n_embd      Embedding / hidden dimension.
    """
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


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

        # query, key and value projections for all heads, in one matmul
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # output projection (feeds the residual stream, so its init is scaled down)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_head = config.n_head
        self.n_embd = config.n_embd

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

        # Flash Attention
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # merge heads back: (B, n_head, T, head_size) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    """
    @brief Position-wise feed-forward network: Linear -> GELU -> Linear (4x expansion).
    """

    def __init__(self, config):
        """
        @brief Build the MLP layers.
        @param config  GPTConfig with n_embd.
        """
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate='tanh')  # tanh approximation, as in GPT-2
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        """
        @brief Apply the MLP.
        @param x  Input of shape (B, T, C).
        @return   Output of shape (B, T, C).
        """
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """
    @brief One transformer block (pre-LayerNorm): attention then MLP, each with a residual connection.
    """

    def __init__(self, config):
        """
        @brief Build the block.
        @param config  GPTConfig.
        """
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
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


class GPT(nn.Module):
    """
    @brief GPT-2 language model: token + position embeddings, a stack of
           transformer blocks, a final LayerNorm and a linear LM head.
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
            wpe=nn.Embedding(config.block_size, config.n_embd),  # position embeddings
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight sharing between the token embedding and the output layer
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        @brief Initialize weights as in GPT-2.

        Linear and Embedding weights ~ N(0, 0.02), biases = 0. Projections into
        the residual stream (marked NANOGPT_SCALE_INIT) are scaled by
        1/sqrt(2 * n_layer), since each block adds to the residual twice.

        @param module  The module to initialize (called on every submodule via apply()).
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        @brief Run the model.
        @param idx      Token ids of shape (B, T).
        @param targets  Optional target token ids of shape (B, T).
        @return         (logits of shape (B, T, vocab_size), loss or None).
        """
        B, T = idx.size()
        assert T <= self.config.block_size, f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"

        # token + position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb

        # transformer blocks
        for block in self.transformer.h:
            x = block(x)

        # final LayerNorm and LM head
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @classmethod
    def from_pretrained(cls, model_name):
        """
        @brief Load pretrained GPT-2 weights from Hugging Face.
        @param model_name  One of "gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl".
        @return            A GPT model with the pretrained weights.
        """
        assert model_name in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}, f"Unsupported model type: {model_name}"

        from transformers import GPT2LMHeadModel
        print("Loading pretrained model from pretrained gpt: %s" % model_name)

        # n_layer, n_head and n_embd are determined by the model size
        config_args = {
            'gpt2': {'n_layer': 12, 'n_head': 12, 'n_embd': 768},          # 124M
            'gpt2-medium': {'n_layer': 24, 'n_head': 16, 'n_embd': 1024},  # 350M
            'gpt2-large': {'n_layer': 36, 'n_head': 20, 'n_embd': 1280},   # 774M
            'gpt2-xl': {'n_layer': 48, 'n_head': 25, 'n_embd': 1600},      # 1558M
        }[model_name]
        config_args['vocab_size'] = 50257
        config_args['block_size'] = 1024

        # our model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith(".attn.bias")]  # buffers, not parameters

        # Hugging Face model
        model_hf = GPT2LMHeadModel.from_pretrained(model_name)
        sd_hf = model_hf.state_dict()
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith(".attn.masked_bias")]  # buffers, not parameters
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith(".attn.bias")]         # buffers, not parameters

        # Hugging Face uses Conv1D for these, so their weights are transposed
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']

        assert len(sd_keys) == len(sd_keys_hf), f"Number of keys in state dicts do not match: {len(sd_keys)} vs {len(sd_keys_hf)}"

        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        @brief Create an AdamW optimizer with weight decay applied only to 2D+ parameters.

        Weight matrices and embeddings (dim >= 2) are decayed; biases and
        LayerNorm parameters (dim < 2) are not. Uses the fused AdamW kernel on CUDA.

        @param weight_decay   Weight decay for the decayed group.
        @param learning_rate  Initial learning rate.
        @param betas          AdamW (beta1, beta2).
        @param device_type    "cuda" or "cpu".
        @return               The configured torch.optim.AdamW optimizer.
        """
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]

        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"Number of decay parameters: {num_decay_params:,}")
        print(f"Number of no decay parameters: {num_nodecay_params:,}")

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        print(f"Fused AdamW available: {fused_available}, using fused: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, fused=use_fused)
        return optimizer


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
    model = GPT(GPTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint
