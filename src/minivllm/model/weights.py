"""Load HuggingFace GPT-2 weights into the own GPT2 module. Milestone M1."""

"""Load HuggingFace GPT-2 weights into the own GPT2 module. Milestone M1.

Use HF only for the checkpoint and tokenizer, never for the forward pass.
"""
import torch


def copy_hf_weights(model, hf) -> None:
    """Copy weights from an HF GPT2LMHeadModel `hf` into our GPT2 `model`.

    Key names match HF (without the "transformer." prefix), so one loop covers every block.
    Gotcha: HF's Conv1D stores weights as [in, out], while nn.Linear stores [out, in], so every
    2-D weight inside a block (c_attn, c_proj, c_fc) is transposed. LayerNorm weights are 1-D
    and embeddings are copied as they are.
    """
    sd = hf.transformer.state_dict()
    with torch.no_grad():
        model.wte.weight.copy_(sd["wte.weight"])
        model.wpe.weight.copy_(sd["wpe.weight"])
        for name, p in model.ln_f.named_parameters():  # weight, bias
            p.copy_(sd[f"ln_f.{name}"])
        for i, block in enumerate(model.h):
            for name, p in block.named_parameters():  # e.g. "attn.c_attn.weight"
                w = sd[f"h.{i}.{name}"]
                is_linear_weight = name.endswith(".weight") and w.dim() == 2
                p.copy_(w.t() if is_linear_weight else w)
    # lm_head is tied to wte, so there is nothing else to copy.


def load_hf_gpt2(model, name: str = "gpt2") -> None:
    """Download HF's `name` checkpoint and copy it into `model`."""
    from transformers import GPT2LMHeadModel

    hf = GPT2LMHeadModel.from_pretrained(name).eval()
    assert hf.config.n_layer == model.config.n_layer, "layer count mismatch"
    copy_hf_weights(model, hf)
