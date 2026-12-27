"""API integration tests using FastAPI TestClient (real models, isolated DB)."""

from __future__ import annotations

import time
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_hardware_presets_and_settings():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "from-scratch" in r.json()["model_origin"]

    hw = client.get("/api/hardware").json()
    assert hw["device"] in ("mps", "cuda", "cpu")
    assert hw["recommended_preset"] in ("micro", "medium", "small")

    presets = client.get("/api/presets").json()
    assert set(presets) == {"tiny", "micro", "small", "medium", "gpt2_small", "gpt2_small_tied"}
    assert presets["micro"]["params_active"] == 16_052_736

    est = client.post("/api/estimate", json={
        "config": {"emb_dim": 64, "n_heads": 4, "n_layers": 2, "context_length": 32},
        "batch_size": 2,
    })
    assert est.status_code == 200 and est.json()["memory"]["total_approx"] > 0

    s = client.put("/api/settings", json={"show_hardware_warnings": False}).json()
    assert s["show_hardware_warnings"] is False
    client.put("/api/settings", json={"show_hardware_warnings": True})


def test_tokenize_and_architecture_endpoints():
    t = client.post("/api/tokenize", json={"text": "Every effort moves you"}).json()
    assert t["decoded"] == "Every effort moves you"
    assert t["token_count"] == len(t["tokens"]) == 4

    a = client.post("/api/architecture", json={"preset": "micro"}).json()
    assert a["trainable_parameters"] == 16_052_736
    assert a["weight_tied"] is True
    assert len(a["forward_pass"]) == 8  # 2 embeddings + 4 blocks + final norm + head
    assert a["attention"]["heads"] == 4
    assert client.post("/api/architecture", json={}).status_code == 400


def test_generation_stream_compare_history_and_embeddings():
    req = {"prompt": "Every effort moves you", "max_new_tokens": 4, "temperature": 0.7, "seed": 42}
    g = client.post("/api/generate", json=req)
    assert g.status_code == 200
    assert len(g.json()["generated_ids"]) == 4
    assert g.json()["id"].startswith("gen_")

    s = client.post("/api/generate/stream", json=req)
    assert s.status_code == 200
    assert "text/event-stream" in s.headers["content-type"]
    assert '"type": "token"' in s.text and '"type": "done"' in s.text

    c = client.post("/api/generate/compare", json={
        "prompt": "Every effort moves you",
        "variants": [req, {**req, "temperature": 1.2, "seed": 7}],
    }).json()
    assert len(c["variants"]) == 2
    assert len(client.get("/api/generate/history").json()["history"]) >= 2

    e = client.post("/api/embeddings", json={"text": "Every effort moves you"}).json()
    assert len(e["points"]) >= 3
    assert all("x" in p and "y" in p and "token" in p for p in e["points"])


def test_attention_endpoint_returns_real_matrix():
    a = client.post("/api/attention", json={"text": "Every effort moves you", "max_tokens": 6}).json()
    n = len(a["tokens"])
    assert n == 4
    assert len(a["attention"]) == n
    assert all(len(row) == n for row in a["attention"])
    assert a["causal_mask"][0] == [True] + [False] * (n - 1)
    assert len(a["next_token_top_k"]) == 8


def test_evaluation_endpoint():
    r = client.post("/api/evaluate", json={"benchmark": True, "benchmark_iterations": 2})
    assert r.status_code == 200
    d = r.json()
    assert d["evaluation"]["val_loss"] > 0
    assert d["benchmark"]["mean_forward_ms"] > 0
    assert len(d["limitations"]) >= 3


def test_experiments_crud_and_training_job():
    created = client.post("/api/experiments", json={
        "name": "API integration test",
        "description": "tiny CPU run",
        "tags": ["test"],
        "gpt_config": {"context_length": 32, "emb_dim": 64, "n_heads": 4, "n_layers": 2,
                       "norm_type": "rmsnorm", "tie_weights": True, "attn_impl": "sdpa"},
        "training_params": {"learning_rate": 0.002, "batch_size": 8, "epochs": 2,
                            "warmup_steps": 1, "amp_dtype": "none", "device": "cpu", "stride": 16},
    })
    assert created.status_code == 200
    exp = created.json()["experiment"]
    assert exp["id"].startswith("exp_")

    detail = client.get(f"/api/experiments/{exp['id']}").json()
    assert detail["experiment"]["name"] == "API integration test"
    patched = client.patch(f"/api/experiments/{exp['id']}", json={"status": "archived"}).json()
    assert patched["experiment"]["status"] == "archived"

    started = client.post("/api/train", json={
        "experiment_id": exp["id"],
        "model_config": exp["model_config"],
        "training_config": exp["training_config"],
    })
    assert started.status_code == 200
    jid = started.json()["job"]["id"]
    for _ in range(60):
        st = client.get(f"/api/train/status/{jid}").json()
        if st["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.3)
    assert st["status"] == "completed", st.get("error")
    assert len(st["result"]["history"]) == 2
    assert st["result"]["history"][-1]["val_loss"] < st["result"]["history"][0]["val_loss"]

    metrics = client.get("/api/analytics/metrics").json()
    assert any(m["run_id"] == st["run_id"] for m in metrics["metrics"])

    ckpts = client.get("/api/model/checkpoints").json()["checkpoints"]
    assert any(c["run_id"] == st["run_id"] for c in ckpts)

    # Load the freshly trained checkpoint and generate from it.
    loaded = client.post("/api/model/load", json={"checkpoint_id": ckpts[0]["id"]}).json()
    assert loaded["parameters"] > 0
    gen = client.post("/api/generate", json={"prompt": "Every effort moves you", "max_new_tokens": 3})
    assert gen.status_code == 200

    assert client.delete(f"/api/experiments/{exp['id']}").status_code == 200
    assert client.get(f"/api/experiments/{exp['id']}").status_code == 404


def test_documents_upload_search_and_validation():
    up = client.post("/api/documents/upload", files={"file": ("notes.txt", b"Jack Gisburn painted in London. " * 30, "text/plain")})
    assert up.status_code == 200
    doc = up.json()["document"]
    assert doc["filename"] == "notes.txt"
    res = client.post("/api/documents/search", json={"query": "Jack Gisburn", "top_k": 3}).json()
    assert res["results"] and "TF-IDF" in res["method"]
    assert client.post("/api/documents/upload", files={"file": ("bad.exe", b"hi", "application/octet-stream")}).status_code == 400
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 200


def test_frontend_spa_served():
    r = client.get("/")
    assert r.status_code == 200 and "Mini GPT" in r.text
