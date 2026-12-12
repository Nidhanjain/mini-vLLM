"""Own GPT-2 forward pass (not HF's generate). Milestone M1.

Architecture to implement (matches HF "gpt2"):
  wte (token emb), wpe (learned absolute positions, max 1024)
  n_layer x [ ln_1 -> fused qkv -> attention -> out proj -> residual
              ln_2 -> fc (768->3072) -> gelu_new (tanh approx) -> proj (3072->768) -> residual ]
  ln_f -> lm_head (tied to wte)
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import dense_causal_attention

@dataclass
class GPT2Config:

    '''
    Configuration for the GPT-2 model.
    vocab size is the size of the vocabulary,
    n_positions is the maximum number of positions in the input sequence,
    n_embd is the size of the embedding vector, n_layer is the number of transformer layers,
    n_head is the number of attention heads,
    and layer_norm_eps is a small value added to the denominator for numerical stability in layer normalization.
    '''

    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_eps: float = 1e-5

    # property to compute the dimension of each attention head by dividing the embedding size by the number of heads

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class Attention(nn.Module):
    """Multi-head causal self-attention with a fused QKV projection (M1: dense, no cache)."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.c_attn = nn.Linear(
            config.n_embd, 3 * config.n_embd
        )  # 768 -> 2304 (Q, K, V)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)  # output projection

    def forward(self, x: torch.Tensor, attn_ctx=None) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=-1)  # each [B, T, 768]
        # [B, T, 768] -> [B, heads, T, head_dim]
        q, k, v = (
            t.view(B, T, self.n_head, self.head_dim).transpose(1, 2) for t in (q, k, v)
        )
        out = dense_causal_attention(q, k, v)  # [B, heads, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # merge heads
        return self.c_proj(out)


class MLP(nn.Module):
    """768 -> 3072 -> gelu -> 768. Names match HF."""

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class GPT2(nn.Module):

    '''
    GPT-2 model implementation.
    the model consists of an embedding layer, a series of transformer blocks, and a final layer normalization and linear layer for output.
    The forward method takes input_ids, positions, and an attention context as input and returns the
    logits for the next token prediction.

    768->3072 is the size of the feedforward layer in the transformer block, and 3072->768 is the projection back to the embedding size.

    gelu-> 768 is the activation function used in the feedforward layer, which is a smooth approximation of the ReLU function.
    The attention context is used to control the caching of key/value pairs for efficient decoding during generation

    names match hugging face so weight loading is easier. We don't use HF for forward pass because we want to implement our own attention and feedforward layers for efficiency and flexibility.
    '''

    def __init__(self, config: GPT2Config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor = None, attn_ctx=None
    ) -> torch.Tensor:
        """input_ids: [T] or [B, T]. Returns logits [B, T, vocab] ([T, vocab] for 1-D input).

        `positions` is explicit because batched decode puts every sequence at a different
        position. `attn_ctx` (an AttentionContext) is unused in M1 and becomes the cache
        interface from M3.
        """
        squeeze = input_ids.dim() == 1
        if squeeze:
            input_ids = input_ids.unsqueeze(0)
        if positions is None:
            positions = torch.arange(input_ids.shape[-1], device=input_ids.device)

        x = self.wte(input_ids) + self.wpe(positions)
        for block in self.h:
            x = block(x, attn_ctx)
        x = self.ln_f(x)
        logits = x @ self.wte.weight.T  # tied output head
        return logits.squeeze(0) if squeeze else logits


class Block(nn.Module):
    def __init__(self, config: GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.attn = Attention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, attn_ctx=None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), attn_ctx)
        x = x + self.mlp(self.ln_2(x))
        return x
