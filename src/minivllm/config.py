"""Configuration dataclasses. Torch-free on purpose so they are cheap to import in tests."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CacheConfig:
    block_size: int = 16                      # tokens per KV block
    kv_budget_mb: Optional[int] = 256         # total KV memory; num_blocks is derived from this
    num_gpu_blocks: Optional[int] = None      # set directly to override the budget
    dtype: str = "float16"                    # "float32" for CPU equivalence tests


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 2048
    max_model_len: int = 1024                 # GPT-2 context limit
    batching: str = "continuous"              # "continuous" | "static" (ablation)
    preemption_mode: str = "recompute"
    watermark: float = 0.01                   # fraction of blocks kept as a growth reserve


@dataclass
class SamplingParams:
    temperature: float = 0.0                  # 0.0 means greedy
    top_k: int = 0                            # 0 disables
    top_p: float = 1.0
    max_tokens: int = 128
    seed: Optional[int] = None
    stop_token_ids: tuple = ()


@dataclass
class EngineConfig:
    model_name: str = "gpt2"
    device: str = "cpu"
    cache: CacheConfig = field(default_factory=CacheConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
