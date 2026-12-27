"""Pydantic request/response schemas for the Mini GPT API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from minigpt.config import GPTConfig


class ConfigModel(BaseModel):
    vocab_size: int = 50257
    context_length: int = Field(256, ge=8, le=1024)
    emb_dim: int = Field(768, ge=32, le=1024)
    n_heads: int = Field(12, ge=1, le=32)
    n_layers: int = Field(12, ge=1, le=24)
    drop_rate: float = Field(0.1, ge=0.0, lt=1.0)
    qkv_bias: bool = False
    norm_type: Literal["layernorm", "rmsnorm"] = "layernorm"
    tie_weights: bool = False
    attn_impl: Literal["eager", "sdpa"] = "eager"
    grad_checkpointing: bool = False
    ffn_multiplier: int = Field(4, ge=1, le=8)

    @model_validator(mode="after")
    def check_dims(self):
        if self.emb_dim % self.n_heads != 0:
            raise ValueError("emb_dim must be divisible by n_heads")
        return self

    def to_dataclass(self) -> GPTConfig:
        return GPTConfig(**self.model_dump())


class TrainingParams(BaseModel):
    learning_rate: float = Field(0.0004, gt=0, le=0.1)
    batch_size: int = Field(2, ge=1, le=64)
    epochs: int = Field(10, ge=1, le=200)
    weight_decay: float = Field(0.1, ge=0.0, le=1.0)
    optimizer: Literal["adamw", "sgd"] = "adamw"
    grad_accum_steps: int = Field(1, ge=1, le=16)
    max_grad_norm: float = Field(1.0, gt=0, le=10.0)
    warmup_steps: int = Field(5, ge=0, le=200)
    scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    min_lr_ratio: float = Field(0.1, ge=0.0, le=1.0)
    amp_dtype: Literal["auto", "float16", "bfloat16", "none"] = "auto"
    device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    seed: int = Field(42, ge=0, le=2**31 - 1)
    train_ratio: float = Field(0.9, ge=0.5, lt=1.0)
    split_by_tokens: bool = False
    stride: int | None = Field(None, ge=2, le=1024)
    eval_every: int = Field(1, ge=1, le=50)
    save_every_epochs: int = Field(0, ge=0, le=50)
    corpus_text: str | None = Field(None, min_length=64, max_length=5_000_000)
    corpus_path: str | None = None


class GenerationRequest(BaseModel):
    prompt: str = Field("Every effort moves you", min_length=1, max_length=4000)
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    max_new_tokens: int = Field(64, ge=1, le=512)
    temperature: float = Field(0.8, ge=0.0, le=3.0)
    top_k: int = Field(40, ge=0, le=50257)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(1.0, ge=1.0, le=3.0)
    method: Literal["greedy", "multinomial"] = "multinomial"
    seed: int | None = None
    stop_sequences: list[str] = Field(default_factory=list)
    collect_top_tokens: int = Field(0, ge=0, le=10)

    @model_validator(mode="after")
    def check_method(self):
        if self.method == "greedy" and self.temperature > 0:
            # Greedy ignores sampling params; caller can still leave defaults.
            pass
        return self


class CompareRequest(BaseModel):
    prompt: str = Field("Every effort moves you", min_length=1, max_length=4000)
    variants: list[GenerationRequest] = Field(..., min_length=1, max_length=4)


class TokenizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


class AttentionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    layer: int | None = Field(None, ge=0, le=100)
    head: int | None = Field(None, ge=0, le=100)
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    max_tokens: int = Field(48, ge=2, le=64)


class ArchitectureRequest(BaseModel):
    checkpoint_id: str | None = None
    checkpoint_path: str | None = None
    config: ConfigModel | None = None
    preset: str | None = None


class ExperimentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field("", max_length=1000)
    tags: list[str] = Field(default_factory=list)
    gpt_config: ConfigModel
    training_params: TrainingParams
    corpus: str = "the_verdict.txt"
    start_training: bool = False


class ExperimentUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    description: str | None = Field(None, max_length=1000)
    tags: list[str] | None = None
    status: str | None = None


class RunCreate(BaseModel):
    training_params: TrainingParams | None = None
    gpt_config: ConfigModel | None = None


class EvaluateRequest(BaseModel):
    checkpoint_id: str | None = None
    baseline_checkpoint_id: str | None = None
    compare_baseline: bool = False
    prompts: list[str] = Field(default_factory=lambda: ["Every effort moves you"])
    max_new_tokens: int = Field(40, ge=1, le=200)
    benchmark: bool = False
    benchmark_iterations: int = Field(10, ge=1, le=100)


class EstimateRequest(BaseModel):
    config: ConfigModel
    batch_size: int = Field(2, ge=1, le=64)
    amp: bool = True


class SettingsUpdate(BaseModel):
    default_checkpoint: str | None = None
    default_device: Literal["auto", "mps", "cuda", "cpu"] = "auto"
    default_amp: Literal["auto", "float16", "bfloat16", "none"] = "auto"
    max_generation_tokens: int = Field(512, ge=32, le=512)
    show_hardware_warnings: bool = True
