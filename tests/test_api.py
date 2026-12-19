"""Tests for Tier 1 FastAPI Backend, model_service, presets, and 2-Tier separation."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import app  # noqa: E402
from backend.model_service import ModelService  # noqa: E402


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_path"] == "best_model.joblib"
        assert body["calibrator_loaded"] is True
        assert 0.0 < body["threshold"] < 1.0


def test_predict_readme_payload_and_latency() -> None:
    payload = {
        "title": "Top 5 Bí Mật Đằng Sau Thuật Toán YouTube 2026 Mà Không Ai Nói Cho Bạn Biết!",
        "description": "Khám phá cơ chế đề xuất video của YouTube kèm hướng dẫn chi tiết từng bước 00:00 Intro #youtube https://example.com",
        "tags": "youtube|thuat toan youtube|kiem tien youtube|sang tao noi dung|ai",
        "category_id": 28,
        "duration_sec": 745,
        "publish_hour": 19,
        "publish_dayofweek": 5,
        "definition": "hd",
        "caption": True,
        "channel_subscribers": 150000,
        "channel_total_views": 28000000,
        "channel_video_count": 180,
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["prediction"] in (0, 1)
        assert body["label"] in ("Viral Hit", "Normal")
        assert 0.0 <= body["probability"] <= 1.0
        assert body["probability"] == body["viral_probability"]
        assert 0.0 <= body["confidence"] <= 1.0
        assert len(body["top_features"]) == 10
        abs_contribs = [abs(f["contribution"]) for f in body["top_features"]]
        assert abs_contribs == sorted(abs_contribs, reverse=True)
        assert body["latency_ms"] < 2000.0  # Strict margin under 10s SLA


def test_predict_presets_diversity() -> None:
    from frontend.app import PRESETS

    results: dict[str, dict] = {}
    with TestClient(app) as client:
        for key, info in PRESETS.items():
            d = info["data"]
            payload = {
                "title": d["title"],
                "description": d["description"],
                "tags": d["tags"],
                "category_name": d["category_name"],
                "duration_sec": max(d["duration_min"] * 60 + d["duration_sec_rem"], 1),
                "publish_hour": d["publish_hour"],
                "publish_dayofweek": d["publish_dayofweek"],
                "definition": d["definition"],
                "caption": d["caption"],
                "licensed_content": d["licensed_content"],
                "made_for_kids": d["made_for_kids"],
                "channel_subscribers": d["channel_subscribers"],
                "channel_total_views": d["channel_total_views"],
                "channel_video_count": d["channel_video_count"],
                "channel_age_days": d["channel_age_days"],
                "channel_country": d["channel_country"],
                "default_language": d["default_language"],
                "default_audio_language": d["default_audio_language"],
            }
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200, f"Preset {key} failed: {resp.text}"
            results[key] = resp.json()

    # Verify presets span both Viral Hit and Normal predictions
    assert results["normal_video"]["prediction"] == 0
    assert any(results[k]["prediction"] == 1 for k in ("tech_viral", "gaming_viral", "entertainment_viral"))


def test_predict_validation_errors() -> None:
    with TestClient(app) as client:
        # Empty title
        resp = client.post(
            "/predict",
            json={
                "title": "",
                "duration_sec": 300,
                "channel_subscribers": 1000,
                "channel_total_views": 10000,
                "channel_video_count": 20,
            },
        )
        assert resp.status_code == 422

        # Invalid category_id
        resp2 = client.post(
            "/predict",
            json={
                "title": "Valid Title",
                "category_id": 999,
                "duration_sec": 300,
                "channel_subscribers": 1000,
                "channel_total_views": 10000,
                "channel_video_count": 20,
            },
        )
        assert resp2.status_code == 422


def test_predict_iso_timestamps_and_optional_history() -> None:
    payload = {
        "title": "Review Laptop AI 2026 Chi Tiết",
        "description": "Đánh giá hiệu năng thực tế.",
        "tags": ["laptop", "review", "ai 2026"],
        "category_name": "Science & Technology",
        "duration_sec": 620,
        "published_at": "2026-12-18T12:00:00Z",
        "channel_published_at": "2022-01-10T00:00:00Z",
        "channel_subscribers": 85000,
        "channel_total_views": 12000000,
        "channel_video_count": 240,
        "h_logdur_med": 6.4,
        "h_logdur_dev": 0.03,
        "h_gap_days": 3.0,
        "h_gap_med": 4.0,
        "h_gap_ratio": 0.75,
        "top_k": 5,
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200, resp.text
        assert len(resp.json()["top_features"]) == 5


def test_calibrator_support() -> None:
    svc = ModelService()
    svc.calibrator = {"a": 1.0, "b": 0.0}
    assert abs(svc._apply_calibrator(0.25) - 0.25) < 1e-6


def test_frontend_strict_two_tier_separation() -> None:
    """Frontend Tier 2 must NOT directly import backend or ML inference libraries."""
    source = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"backend", "joblib", "lightgbm", "xgboost", "sklearn", "shap"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint(forbidden), f"Frontend violates 2-Tier separation: {imported & forbidden}"


def test_frontend_ui_ux_pro_max_compliance() -> None:
    """Verify ui-ux-pro-max rules: zero UI emojis, semantic CSS tokens, a11y & responsive rules."""
    source = (ROOT / "frontend" / "app.py").read_text(encoding="utf-8")
    # Check no emoji symbols in Unicode emoji blocks (U+1F300..U+1FAFF, U+2600..U+27BF)
    emojis_found = [ch for ch in source if (0x1F300 <= ord(ch) <= 0x1FAFF) or (0x2600 <= ord(ch) <= 0x27BF)]
    assert not emojis_found, f"UI emojis found in frontend/app.py: {set(emojis_found)}"

    for required_token in (
        "--color-primary: #1E40AF",
        "prefers-reduced-motion",
        ":focus-visible",
        "@media (max-width: 768px)",
        'aria-hidden="true"',
        "Fira Code",
        "Fira Sans",
    ):
        assert required_token in source, f"Missing ui-ux-pro-max requirement: {required_token}"


def test_single_pass_transform_parity() -> None:
    """Verify fast single-pass inference matches raw artifact + apply_platt exactly."""
    import numpy as np

    from backend.schemas import PredictRequest
    from module3.evaluation import apply_platt

    svc = ModelService()
    svc.load()
    req = PredictRequest(
        title="Hướng dẫn tự động hóa YouTube với AI 2026",
        description="Chi tiết từng bước 00:00 Intro #ai https://example.com",
        tags="ai|youtube|automation",
        category_id=28,
        duration_sec=600,
        publish_hour=19,
        publish_dayofweek=5,
        channel_subscribers=50000,
        channel_total_views=5000000,
        channel_video_count=120,
        h_logdur_med=6.2,
        h_logdur_dev=0.19,
        h_gap_days=3.0,
        h_gap_med=4.0,
        h_gap_ratio=0.75,
    )
    X_df, _ = svc._build_dataframe(req)
    art = svc.pipeline
    if isinstance(art, dict):
        fb = art["feature_builder"]
        n_tab = art["n_tab"]
        side_cols = art["side_cols"]
        M_ref = np.hstack([fb.transform(X_df)[:, :n_tab].toarray(), X_df[side_cols].to_numpy(dtype=float)])
        raw_ref = float(np.mean([m.predict_proba(M_ref)[0, 1] for m in art["models"]]))
        ref_prob = float(apply_platt(art["calibrator"], np.array([raw_ref]))[0])
    else:
        ref_prob = float(art.predict_proba(X_df)[0, 1])

    resp = svc.predict(req)
    assert abs(resp.probability - round(ref_prob, 4)) <= 1e-4
