"""Unit tests for the from-scratch GPT core, tokenizer, generation, and tracking."""

from __future__ import annotations

import math
import torch
import pytest

from minigpt.attention import causal_mask_matrix, extract_attention
from minigpt.baseline import GPTModel as BaselineGPTModel
from minigpt.config import GPTConfig, NOTEBOOK_TRAINING_CONFIG, config_summary, preset_config
from minigpt.data import build_dataloaders, load_corpus
from minigpt.evaluation import benchmark_inference, evaluate_model
from minigpt.experiments import ExperimentStore
from minigpt.generation import GenerationParams, generate_from_text
from minigpt.hardware import amp_dtype_for, detect_hardware, estimate_training_memory_gb, torch_device
from minigpt.model import GPTModel
from minigpt.rag import DocumentStore, chunk_text, sanitize_filename, validate_upload
from minigpt.tokenizer import encode_text, inspect_tokens
from minigpt.training import Trainer, TrainingConfig, lr_multiplier, perplexity, set_seed


def tiny_cfg(**overrides):
    base = dict(
        vocab_size=50257, context_length=32, emb_dim=64, n_heads=4, n_layers=2,
        drop_rate=0.0, norm_type="layernorm", tie_weights=False, attn_impl="eager",
    )
    return GPTConfig(**{**base, **overrides})


def test_config_parameter_formula_matches_modules():
    for cfg in [
        tiny_cfg(),
        tiny_cfg(tie_weights=True, norm_type="rmsnorm", qkv_bias=True, ffn_multiplier=2),
        preset_config("micro"),
        GPTConfig.from_dict({**NOTEBOOK_TRAINING_CONFIG, "context_length": 1024}),
    ]:
        model = GPTModel(cfg)
        assert model.num_parameters() == cfg.num_parameters
        assert cfg.parameter_counts["total"] == cfg.parameter_counts["tied"] + cfg.parameter_counts["output_head"]
        assert config_summary(cfg)["params_active"] == cfg.num_parameters


def test_gpt2_small_parameter_reconciliation():
    cfg = GPTConfig.from_dict(NOTEBOOK_TRAINING_CONFIG)  # ctx=256
    assert cfg.parameter_counts["total"] == 162_419_712
    assert cfg.parameter_counts["tied"] == 123_822_336
    cfg1024 = GPTConfig.from_dict({**NOTEBOOK_TRAINING_CONFIG, "context_length": 1024})
    assert cfg1024.parameter_counts["total"] == 163_009_536
    assert cfg1024.parameter_counts["tied"] == 124_412_160


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_exact_baseline_parity(attn_impl):
    base_cfg = tiny_cfg()
    set_seed(7)
    base = BaselineGPTModel(base_cfg.to_dict())
    imp = GPTModel(tiny_cfg(attn_impl=attn_impl))
    imp.load_state_dict_compatible(base.state_dict())
    base.eval(); imp.eval()
    x = torch.randint(0, 50257, (2, base_cfg.context_length))
    with torch.no_grad():
        a = base(x)
        b = imp(x)
    assert a.shape == b.shape == (2, base_cfg.context_length, 50257)
    tol = 1e-5 if attn_impl == "sdpa" else 0.0
    assert (a - b).abs().max().item() <= tol


def test_kv_cache_equivalence():
    cfg = tiny_cfg(attn_impl="sdpa", norm_type="rmsnorm", tie_weights=True)
    set_seed(3)
    m = GPTModel(cfg).eval()
    ids = torch.randint(0, 50257, (1, 12))
    with torch.no_grad():
        full = m(ids)
        logits, info = m(ids[:, :5], use_cache=True)
        step = m(ids[:, 5:], past_kv=info["past_kv"], position_ids=torch.arange(5, 12))
    assert torch.allclose(full[:, 5:], step, atol=2e-5)


def test_attention_is_causal_and_rows_sum_to_one():
    cfg = tiny_cfg(attn_impl="sdpa")
    set_seed(1)
    m = GPTModel(cfg).eval()
    out = extract_attention(m, "Every effort moves you", device="cpu", max_tokens=8)
    mat = torch.tensor(out["attention"])
    assert mat.shape == (out["n_layers"], out["n_heads"], len(out["tokens"]), len(out["tokens"]))[2:]
    assert torch.allclose(mat.sum(dim=-1), torch.ones(len(out["tokens"])), atol=1e-4)
    mask = torch.tensor(causal_mask_matrix(len(out["tokens"])))
    upper = torch.triu(torch.ones_like(mask), diagonal=1).bool()
    assert mat[upper].abs().max().item() == 0.0


def test_tokenizer_round_trip_and_offsets():
    text = 'Every effort moves you, "I had always thought" — café'
    data = inspect_tokens(text)
    assert data["decoded"] == text
    assert len(data["tokens"]) == data["token_count"] == len(data["token_ids"])
    assert data["tokens"][0]["byte_start"] == 0
    assert data["tokens"][-1]["byte_end"] == data["byte_count"]
    assert encode_text(text) == data["token_ids"]
    assert data["vocab_size"] == 50257


def test_generation_controls_are_deterministic():
    cfg = tiny_cfg(attn_impl="sdpa", norm_type="rmsnorm", tie_weights=True)
    set_seed(11)
    m = GPTModel(cfg).eval()
    p = GenerationParams(prompt="Every effort", max_new_tokens=6, seed=42, temperature=0.8, top_k=20, top_p=0.9)
    r1 = generate_from_text(m, p.prompt, p)
    r2 = generate_from_text(m, p.prompt, p)
    assert r1.generated_text == r2.generated_text
    assert len(r1.generated_ids) == 6
    greedy = generate_from_text(m, p.prompt, GenerationParams(
        prompt=p.prompt, max_new_tokens=6, method="greedy", temperature=0))
    assert greedy.generated_text == greedy.generated_text
    assert greedy.step_entropies is not None


def test_training_reduces_loss_and_checkpoint_roundtrip(tmp_path):
    cfg = tiny_cfg(context_length=32, emb_dim=64, n_layers=2, norm_type="rmsnorm", tie_weights=True)
    corpus = load_corpus()
    data = build_dataloaders(corpus, max_length=32, stride=16, batch_size=8, seed=42)
    tc = TrainingConfig(
        learning_rate=0.002, batch_size=8, epochs=4, warmup_steps=2,
        amp_dtype="none", device="cpu", save_every_epochs=0,
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    result = Trainer(GPTModel(cfg), data["train_loader"], data["val_loader"], tc).train()
    assert len(result.history) == 4
    assert result.history[-1].val_loss < result.history[0].val_loss
    assert result.best_checkpoint is not None
    m2, meta = GPTModel.load_checkpoint(result.best_checkpoint)
    assert m2.num_parameters() == cfg.num_parameters
    assert meta["val_loss"] == pytest.approx(result.best_val_loss, rel=1e-4)
    assert perplexity(0.0) == 1.0
    assert perplexity(25.0) is None


def test_lr_schedules_and_hardware_helpers():
    assert lr_multiplier(0, 10, 2, "cosine", 0.1) == pytest.approx(0.5)
    assert lr_multiplier(0, 10, 2, "linear", 0.2) == pytest.approx(0.5)
    assert lr_multiplier(10, 10, 0, "linear", 0.1) == pytest.approx(0.1)
    assert lr_multiplier(5, 10, 0, "constant", 0.1) == 1.0
    hw = detect_hardware()
    assert hw.device in ("mps", "cuda", "cpu")
    assert amp_dtype_for(torch_device("mps"), "auto") is None
    assert amp_dtype_for(torch_device("mps"), "float16") == torch.float16
    mem = estimate_training_memory_gb(preset_config("micro"), batch_size=4, amp=True)
    assert mem["total_approx"] > 0


def test_experiment_store_crud_and_pruning(tmp_path):
    db = ExperimentStore(tmp_path / "exp.db")
    e = db.create_experiment("test", tiny_cfg().to_dict(), {})
    r = db.start_run(e["id"], {}, tiny_cfg().to_dict())
    db.add_metric(r["id"], {"epoch": 1, "step": 1, "train_loss": 3.0, "val_loss": 3.2})
    assert len(db.get_metrics(r["id"])) == 1
    c1 = db.register_checkpoint(str(tmp_path / "run_a_epoch001.pt"), run_id=r["id"], experiment_id=e["id"], val_loss=3.2)
    (tmp_path / "run_a_epoch001.pt").write_bytes(b"checkpoint")
    c2 = db.register_checkpoint(str(tmp_path / "run_a_epoch002.pt"), run_id=r["id"], experiment_id=e["id"], val_loss=3.0, is_best=True)
    (tmp_path / "run_a_epoch002.pt").write_bytes(b"checkpoint")
    db.finish_run(r["id"], "completed", {"best_val_loss": 3.0})
    assert db.get_experiment(e["id"])["status"] == "completed"
    # Files outside artifacts/checkpoints are not deleted, but rows are pruned to best only.
    pruned = db.prune_checkpoints()
    assert c1["id"] in pruned["ids"]
    assert c2["id"] not in pruned["ids"]
    assert len(db.list_checkpoints()) == 1
    g = db.add_generation("hi", {"generated_text": "there", "full_text": "hi there"}, {"temperature": 0.8})
    assert db.get_generation(g["id"])["generated_text"] == "there"


def test_rag_upload_validation_and_search(tmp_path):
    assert sanitize_filename("../../evil.txt") == "evil.txt"
    assert len(chunk_text("word " * 500, max_chars=200, overlap=20)) > 1
    with pytest.raises(ValueError):
        validate_upload(b"\x00binary", "bad.txt")
    with pytest.raises(ValueError):
        validate_upload(b"text", "bad.exe")
    docs = DocumentStore(ExperimentStore(tmp_path / "rag.db"))
    doc = docs.add_document("notes.txt", b"Jack Gisburn painted a famous portrait in London. " * 20)
    assert doc["chunk_count"] >= 1
    res = docs.search("Jack Gisburn portrait")
    assert res["results"] and res["results"][0]["doc_id"] == doc["id"]
    assert docs.delete_document(doc["id"])


def test_evaluation_and_benchmark():
    cfg = tiny_cfg(context_length=32, norm_type="rmsnorm", tie_weights=True)
    data = build_dataloaders(load_corpus(), max_length=32, stride=16, batch_size=4)
    m = GPTModel(cfg).eval()
    ev = evaluate_model(m, data["train_loader"], data["val_loader"])
    assert ev["val_loss"] > 0 and ev["parameters"] == cfg.num_parameters
    bench = benchmark_inference(m, seq_len=16, iterations=2, device="cpu")
    assert bench["mean_forward_ms"] > 0
    assert bench["tokens_per_second"] > 0
