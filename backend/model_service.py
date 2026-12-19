"""Model loading, preprocessing parity, inference, TreeSHAP explanation, and advice engine."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from backend.schemas import (
    FeatureContribution,
    PredictRequest,
    PredictResponse,
    Recommendation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from module3.evaluation import apply_platt  # noqa: E402

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
WEEKDAY_VI = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]

HIST_COLS = ["h_logdur_med", "h_logdur_dev", "h_gap_days", "h_gap_med", "h_gap_ratio"]

FEATURE_META: dict[str, tuple[str, str]] = {
    "duration_sec": ("Thời lượng video", "content"),
    "log_duration": ("Log thời lượng video", "content"),
    "hour": ("Khung giờ phát hành (VN)", "timing"),
    "weekday": ("Thứ phát hành (VN)", "timing"),
    "is_weekend": ("Đăng vào cuối tuần", "timing"),
    "channel_age_days": ("Tuổi kênh YouTube", "channel"),
    "channel_subscribers": ("Số người đăng ký (Subscribers)", "channel"),
    "channel_total_views": ("Tổng lượt xem toàn kênh", "channel"),
    "channel_video_count": ("Tổng số video của kênh", "channel"),
    "tag_count": ("Số lượng thẻ Tags", "content"),
    "desc_full_char_len": ("Độ dài mô tả (ký tự)", "content"),
    "desc_full_word_count": ("Số từ trong mô tả", "content"),
    "desc_url_count": ("Số liên kết (URL) trong mô tả", "content"),
    "desc_hashtag_count": ("Số lượng Hashtag (#)", "content"),
    "desc_has_timestamps": ("Mục lục thời gian (Timestamps)", "content"),
    "title_len": ("Độ dài tiêu đề", "content"),
    "title_char_len": ("Độ dài tiêu đề", "content"),
    "title_word_count": ("Số từ trong tiêu đề", "content"),
    "title_has_digit": ("Tiêu đề chứa con số", "content"),
    "title_has_number": ("Tiêu đề chứa con số", "content"),
    "title_upper_ratio": ("Tỷ lệ chữ IN HOA ở tiêu đề", "content"),
    "tags_missing": ("Thiếu thẻ Tags", "content"),
    "description_missing": ("Thiếu phần mô tả", "content"),
    "default_audio_language_missing": ("Thiếu ngôn ngữ âm thanh", "technical"),
    "topic_categories_missing": ("Thiếu phân loại chủ đề", "technical"),
    "category_name": ("Danh mục video", "content"),
    "channel_country": ("Quốc gia kênh", "channel"),
    "default_language": ("Ngôn ngữ mặc định", "technical"),
    "default_audio_language": ("Ngôn ngữ âm thanh", "technical"),
    "dimension": ("Định dạng video (2D/3D)", "technical"),
    "definition": ("Chất lượng hình ảnh (HD/SD)", "technical"),
    "caption": ("Phụ đề (CC)", "technical"),
    "licensed_content": ("Bản quyền nội dung", "technical"),
    "made_for_kids": ("Nội dung trẻ em", "technical"),
    "h_logdur_med": ("Trung vị thời lượng kênh (lịch sử)", "history"),
    "h_logdur_dev": ("Độ lệch thời lượng so với kênh", "history"),
    "h_gap_days": ("Khoảng cách từ video trước", "history"),
    "h_gap_med": ("Tần suất đăng trung vị kênh", "history"),
    "h_gap_ratio": ("Tỷ lệ nhịp đăng so với thói quen", "history"),
}


def _flatten_text(text: str) -> str:
    s = re.sub(r"[\r\n\t]+", " ", str(text or ""))
    return re.sub(r"\s+", " ", s).strip()


def _normalize_tags(raw_tags: str | list[str]) -> tuple[str, int]:
    if isinstance(raw_tags, list):
        items = [str(t).strip() for t in raw_tags if str(t).strip()]
    else:
        text = str(raw_tags or "").strip()
        if not text:
            items = []
        else:
            sep = "|" if "|" in text else ","
            items = [part.strip() for part in text.split(sep) if part.strip()]
    return "|".join(items), len(items)


def _format_duration(seconds: int) -> str:
    mins, secs = divmod(max(int(seconds), 0), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}g {mins}p {secs}s"
    if mins > 0:
        return f"{mins}p {secs:02d}s"
    return f"{secs}s"


def _format_compact_number(n: float | int) -> str:
    val = float(n)
    if val >= 1_000_000_000:
        return f"{val / 1_000_000_000:.2f}B"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"{val / 1_000:.1f}K"
    return f"{int(round(val)):,}"


def _resolve_timestamps(req: PredictRequest) -> tuple[str, str, int, int, int]:
    """Return UTC ISO strings (published_at, channel_published_at) and VN (hour, weekday, age_days)."""
    if req.published_at:
        pub_dt = pd.to_datetime(req.published_at, utc=True, errors="raise").to_pydatetime()
        pub_vn = pub_dt.astimezone(VN_TZ)
        hour = pub_vn.hour
        weekday = pub_vn.weekday()
    else:
        hour = req.publish_hour if req.publish_hour is not None else 19
        weekday = req.publish_dayofweek if req.publish_dayofweek is not None else 5
        now_vn = datetime.now(VN_TZ).replace(minute=0, second=0, microsecond=0)
        delta_days = (weekday - now_vn.weekday()) % 7
        pub_vn = (now_vn + timedelta(days=delta_days)).replace(hour=hour)
        pub_dt = pub_vn.astimezone(timezone.utc)

    if req.channel_published_at:
        ch_dt = pd.to_datetime(req.channel_published_at, utc=True, errors="raise").to_pydatetime()
        age_days = max(int((pub_dt - ch_dt).total_seconds() // 86400), 0)
    else:
        age_days = req.channel_age_days if req.channel_age_days is not None else 1095
        ch_dt = pub_dt - timedelta(days=age_days)

    return (
        pub_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        ch_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        hour,
        weekday,
        age_days,
    )


class ModelService:
    """Encapsulates model artifact lifecycle, feature preparation, inference, and SHAP."""

    def __init__(
        self,
        model_path: Path | None = None,
        meta_path: Path | None = None,
    ) -> None:
        model_dir = PROJECT_ROOT / "backend" / "model"
        env_model = os.getenv("MODEL_PATH")
        env_meta = os.getenv("MODEL_META_PATH")

        if model_path is not None:
            self.model_path = Path(model_path)
        elif env_model:
            self.model_path = Path(env_model)
        elif (model_dir / "best_model.joblib").exists():
            self.model_path = model_dir / "best_model.joblib"
        else:
            self.model_path = model_dir / "lgbm_pipeline.joblib"

        if meta_path is not None:
            self.meta_path = Path(meta_path)
        elif env_meta:
            self.meta_path = Path(env_meta)
        else:
            candidate = self.model_path.with_name(f"{self.model_path.stem}_meta.json")
            if candidate.exists():
                self.meta_path = candidate
            elif (model_dir / "best_model_meta.json").exists():
                self.meta_path = model_dir / "best_model_meta.json"
            else:
                self.meta_path = model_dir / "lgbm_meta.json"

        self.pipeline: Any = None
        self.calibrator: Any = None
        self.meta: dict[str, Any] = {}
        self.threshold: float = 0.3434
        self.model_name: str = "Uninitialized"
        self.started_at: float = time.time()

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file mô hình tại {self.model_path}")

        self.pipeline = joblib.load(self.model_path)
        self.calibrator = None

        # Support bundled dict ensemble artifacts: {feature_builder, n_tab, side_cols, models, calibrator}
        if isinstance(self.pipeline, dict) and self.pipeline.get("calibrator") is not None:
            self.calibrator = self.pipeline["calibrator"]

        if self.meta_path.exists():
            with open(self.meta_path, encoding="utf-8") as f:
                self.meta = json.load(f)
            self.threshold = float(self.meta.get("threshold", 0.5))
            self.model_name = str(self.meta.get("model", self.model_path.stem))

            cal_name = self.meta.get("calibrator_file")
            if self.calibrator is None and cal_name:
                cal_path = self.model_path.parent / cal_name
                if cal_path.exists():
                    self.calibrator = joblib.load(cal_path)
        else:
            self.meta = {}
            self.threshold = 0.5
            self.model_name = self.model_path.stem

    def _apply_calibrator(self, raw_prob: float) -> float:
        if self.calibrator is None:
            return raw_prob

        cal = self.calibrator
        if isinstance(cal, dict) and ("a" in cal and "b" in cal):
            p = float(np.clip(raw_prob, 1e-6, 1.0 - 1e-6))
            logit = np.log(p / (1.0 - p))
            return float(1.0 / (1.0 + np.exp(-(cal["a"] * logit + cal["b"]))))
        if hasattr(cal, "predict_proba"):
            return float(apply_platt(cal, np.array([raw_prob]))[0])
        if hasattr(cal, "predict"):
            return float(np.clip(cal.predict(np.array([raw_prob]))[0], 0.0, 1.0))
        return raw_prob

    def _build_dataframe(self, req: PredictRequest) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Build 1-row DataFrame matching prepare_dataset_split.py preprocessing."""
        title_clean = _flatten_text(req.title)
        full_desc = _flatten_text(req.description)
        tags_str, tag_count = _normalize_tags(req.tags)

        desc_full_char_len = len(full_desc)
        desc_full_word_count = len(full_desc.split()) if full_desc else 0
        desc_url_count = len(re.findall(r"https?://", full_desc))
        desc_hashtag_count = len(re.findall(r"#\w+", full_desc))
        desc_has_timestamps = int(bool(re.search(r"\b\d{1,2}:\d{2}\b", full_desc)))
        desc_truncated = full_desc[:500]

        published_at, channel_published_at, hour, weekday, age_days = _resolve_timestamps(req)

        row: dict[str, Any] = {
            "title": title_clean,
            "description": desc_truncated,
            "tags": tags_str,
            "tag_count": tag_count,
            "topic_categories": req.topic_categories or "",
            "category_id": req.category_id,
            "category_name": req.category_name,
            "published_at": published_at,
            "channel_published_at": channel_published_at,
            "duration_sec": int(req.duration_sec),
            "dimension": req.dimension,
            "definition": req.definition,
            "caption": bool(req.caption),
            "licensed_content": bool(req.licensed_content),
            "made_for_kids": bool(req.made_for_kids),
            "channel_country": req.channel_country.upper(),
            "channel_subscribers": int(req.channel_subscribers),
            "channel_total_views": int(req.channel_total_views),
            "channel_video_count": int(req.channel_video_count),
            "default_language": req.default_language or "vi",
            "default_audio_language": req.default_audio_language or "",
            "desc_full_char_len": desc_full_char_len,
            "desc_full_word_count": desc_full_word_count,
            "desc_url_count": desc_url_count,
            "desc_hashtag_count": desc_hashtag_count,
            "desc_has_timestamps": desc_has_timestamps,
        }
        for h_col in HIST_COLS:
            val = getattr(req, h_col, None)
            row[h_col] = np.nan if val is None else float(val)

        derived_context = {
            **row,
            "hour": hour,
            "weekday": weekday,
            "channel_age_days": age_days,
            "title_len": len(title_clean),
            "title_has_digit": int(bool(re.search(r"\d", title_clean))),
            "title_upper_ratio": sum(ch.isupper() for ch in title_clean) / max(len(title_clean), 1),
            "tags_missing": int(tag_count == 0),
            "description_missing": int(desc_full_char_len == 0),
            "default_audio_language_missing": int(not bool(req.default_audio_language.strip())),
            "topic_categories_missing": int(not bool(req.topic_categories.strip())),
        }
        return pd.DataFrame([row]), derived_context

    def _transform_once(self, X_df: pd.DataFrame) -> tuple[list[Any], Any, list[str]]:
        """Run feature transformation once and return (models, X_transformed, feature_names)."""
        # Format 1: Multi-seed dict artifact from Track 2 v2 (feature_builder, n_tab, side_cols, models)
        if isinstance(self.pipeline, dict) and "models" in self.pipeline:
            fb = self.pipeline["feature_builder"]
            n_tab = int(self.pipeline["n_tab"])
            side_cols = list(self.pipeline.get("side_cols", []))

            # Skip unused TF-IDF vectorizers when LGBMFeatureBuilder exposes _prep/_tabular
            if hasattr(fb, "_prep") and hasattr(fb, "_tabular"):
                tab = fb._tabular(fb._prep(X_df)).to_numpy(dtype=np.float32)[:, :n_tab]
            else:
                tab = fb.transform(X_df)[:, :n_tab].toarray()

            if side_cols:
                side_arr = np.column_stack(
                    [
                        pd.to_numeric(X_df[c], errors="coerce").to_numpy(dtype=float)
                        if c in X_df.columns
                        else np.full(len(X_df), np.nan, dtype=float)
                        for c in side_cols
                    ]
                )
                X_tr = np.hstack([tab, side_arr])
            else:
                X_tr = tab

            tab_names = (
                list(fb.tabular_names_)[:n_tab]
                if hasattr(fb, "tabular_names_")
                else list(self.meta.get("model_feature_columns", []))[:n_tab]
            )
            feature_names = tab_names + side_cols
            return list(self.pipeline["models"]), X_tr, feature_names

        # Format 2: Standard scikit-learn Pipeline
        if not hasattr(self.pipeline, "steps") or len(self.pipeline.steps) < 2:
            return [self.pipeline], X_df, []

        transformer = self.pipeline[:-1]
        model = self.pipeline.steps[-1][1]
        X_tr = transformer.transform(X_df)

        last_tr = self.pipeline.steps[-2][1]
        if hasattr(last_tr, "feature_names_"):
            feature_names = list(last_tr.feature_names_)
        elif hasattr(transformer, "get_feature_names_out"):
            feature_names = list(transformer.get_feature_names_out())
        else:
            feature_names = [f"feature_{i}" for i in range(X_tr.shape[1])]
        return [model], X_tr, feature_names

    @staticmethod
    def _single_model_contributions(model: Any, X_tr: Any) -> tuple[np.ndarray, float]:
        """Compute exact per-feature SHAP contributions (in log-odds) for one estimator."""
        model_cls_name = type(model).__name__.lower()

        # 1. LightGBM native C++ exact TreeSHAP
        if "lgbm" in model_cls_name or "lightgbm" in model_cls_name:
            contrib = model.predict(X_tr, pred_contrib=True)
            arr = contrib.toarray().ravel() if sp.issparse(contrib) else np.asarray(contrib).ravel()
            return arr[:-1], float(arr[-1])

        # 2. XGBoost native exact TreeSHAP
        if "xgb" in model_cls_name:
            import xgboost as xgb

            dmat = xgb.DMatrix(X_tr)
            arr = np.asarray(model.get_booster().predict(dmat, pred_contribs=True)).ravel()
            return arr[:-1], float(arr[-1])

        # 3. Linear models (e.g., Baseline LogisticRegression)
        if hasattr(model, "coef_") and hasattr(model, "intercept_"):
            row_vec = X_tr.toarray().ravel() if sp.issparse(X_tr) else np.asarray(X_tr).ravel()
            vals = model.coef_.ravel() * row_vec
            return vals, float(model.intercept_.ravel()[0])

        # 4. Generic TreeExplainer fallback
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_tr)
        if isinstance(sv, list):
            sv = sv[1]
        vals = np.asarray(sv).ravel()
        base = explainer.expected_value
        if isinstance(base, (list, np.ndarray)):
            base = base[-1]
        return vals, float(base)

    @classmethod
    def _compute_contributions(
        cls, models: list[Any], feature_names: list[str], X_tr: Any
    ) -> tuple[np.ndarray, float]:
        """Average exact TreeSHAP contributions across single or multi-seed ensemble models."""
        if not feature_names or not models:
            return np.array([]), 0.0
        parts = [cls._single_model_contributions(m, X_tr) for m in models]
        vals = np.mean([v for v, _ in parts], axis=0)
        base = float(np.mean([b for _, b in parts]))
        return vals, base

    def _format_feature(
        self,
        name: str,
        contribution: float,
        ctx: dict[str, Any],
        x_val: float | None,
    ) -> FeatureContribution:
        direction = "positive" if contribution >= 0 else "negative"

        if name in FEATURE_META:
            label_vi, group = FEATURE_META[name]
            val_disp = self._format_value(name, ctx)
            return FeatureContribution(
                feature=name,
                label_vi=label_vi,
                value_display=val_disp,
                contribution=round(float(contribution), 4),
                direction=direction,  # type: ignore[arg-type]
                feature_group=group,  # type: ignore[arg-type]
            )

        # Text / TF-IDF token features (title_*, desc_*, tags_*)
        for prefix, zone_vi in (
            ("title_", "Từ khóa tiêu đề"),
            ("desc_", "Từ khóa mô tả"),
            ("tags_", "Từ khóa tags"),
        ):
            if name.startswith(prefix):
                token = name[len(prefix) :]
                present = x_val is not None and x_val > 0
                val_disp = f"Xuất hiện ('{token}')" if present else f"Không chứa '{token}'"
                return FeatureContribution(
                    feature=name,
                    label_vi=f"{zone_vi}: '{token}'",
                    value_display=val_disp,
                    contribution=round(float(contribution), 4),
                    direction=direction,  # type: ignore[arg-type]
                    feature_group="keyword",
                )

        return FeatureContribution(
            feature=name,
            label_vi=name.replace("_", " ").capitalize(),
            value_display=str(ctx.get(name, f"{x_val:.2f}" if x_val is not None else "N/A")),
            contribution=round(float(contribution), 4),
            direction=direction,  # type: ignore[arg-type]
            feature_group="content",
        )

    @staticmethod
    def _format_value(name: str, ctx: dict[str, Any]) -> str:
        val = ctx.get(name)
        if name == "duration_sec":
            return _format_duration(int(val or 0))
        if name == "hour":
            return f"{int(val):02d}:00 (giờ VN)"
        if name == "weekday":
            return WEEKDAY_VI[int(val) % 7]
        if name == "channel_age_days":
            days = int(val or 0)
            return f"{days:,} ngày (~{days / 365:.1f} năm)"
        if name in ("channel_subscribers", "channel_total_views", "channel_video_count"):
            return _format_compact_number(val or 0)
        if name == "title_upper_ratio":
            return f"{float(val or 0) * 100:.1f}%"
        if name in (
            "desc_has_timestamps",
            "title_has_digit",
            "caption",
            "licensed_content",
            "made_for_kids",
            "tags_missing",
            "description_missing",
            "default_audio_language_missing",
            "topic_categories_missing",
        ):
            return "Có" if bool(val) else "Không"
        if name == "desc_full_char_len":
            return f"{int(val or 0):,} ký tự"
        if name == "desc_full_word_count":
            return f"{int(val or 0):,} từ"
        if name == "title_len":
            return f"{int(val or 0)} ký tự"
        if name == "tag_count":
            return f"{int(val or 0)} thẻ"
        if name in ("desc_url_count", "desc_hashtag_count"):
            return f"{int(val or 0)}"
        if name == "definition":
            return str(val or "hd").upper()
        if name in HIST_COLS:
            return "Kênh mới (NaN)" if val is None or pd.isna(val) else f"{float(val):.2f}"
        return str(val)

    @staticmethod
    def _build_recommendations(
        ctx: dict[str, Any],
        top_features: list[FeatureContribution],
        probability: float,
        threshold: float,
    ) -> list[Recommendation]:
        tips: list[Recommendation] = []
        neg_names = {f.feature for f in top_features if f.contribution < -0.03}

        # 1. Title length & hook
        title_len = int(ctx["title_len"])
        if title_len < 30 or title_len > 90 or "title_len" in neg_names:
            tips.append(
                Recommendation(
                    title="Tối ưu độ dài & cấu trúc tiêu đề",
                    detail=(
                        f"Tiêu đề hiện tại dài {title_len} ký tự. Khung tiêu đề gọn từ 45–80 ký tự, "
                        "kết hợp con số cụ thể hoặc câu hỏi gợi tò mò thường cải thiện tỷ lệ nhấp (CTR)."
                    ),
                    priority="high",
                )
            )
        elif not ctx["title_has_digit"]:
            tips.append(
                Recommendation(
                    title="Thử bổ sung con số cụ thể vào tiêu đề",
                    detail="Các tiêu đề dạng danh sách hoặc mốc số liệu (vd: 'Top 5...', '2026', '24 giờ') giúp người xem định hình nhanh giá trị video.",
                    priority="medium",
                )
            )

        # 2. Tags completeness
        tag_count = int(ctx["tag_count"])
        if tag_count < 5 or "tag_count" in neg_names or "tags_missing" in neg_names:
            tips.append(
                Recommendation(
                    title="Bổ sung bộ thẻ Tags liên quan",
                    detail=(
                        f"Video đang có {tag_count} thẻ tags. Nên điền 8–18 từ khóa gồm từ khóa chính, "
                        "từ khóa ngách tiếng Việt không dấu/có dấu và tên chủ đề để hỗ trợ phân phối ban đầu."
                    ),
                    priority="high" if tag_count == 0 else "medium",
                )
            )

        # 3. Publishing window (VN prime time: 18h-21h)
        hour = int(ctx["hour"])
        if hour < 17 or hour > 22 or "hour" in neg_names:
            tips.append(
                Recommendation(
                    title="Cân nhắc khung giờ vàng Việt Nam (18:00 – 21:00)",
                    detail=(
                        f"Lịch đăng hiện tại là {hour:02d}:00 ({WEEKDAY_VI[int(ctx['weekday'])]}). "
                        "Đẩy lịch sang khung 18:00–21:00 (đặc biệt Thứ 6 – Chủ nhật) giúp tăng tương tác sớm."
                    ),
                    priority="medium",
                )
            )

        # 4. Description depth & timestamps
        if int(ctx["desc_full_char_len"]) < 150 or not ctx["desc_has_timestamps"]:
            missing_parts = []
            if int(ctx["desc_full_char_len"]) < 150:
                missing_parts.append("tóm tắt nội dung chi tiết (≥ 200 ký tự)")
            if not ctx["desc_has_timestamps"] and int(ctx["duration_sec"]) >= 180:
                missing_parts.append("mục lục Timestamps (00:00, 02:30...)")
            if int(ctx["desc_hashtag_count"]) == 0:
                missing_parts.append("2–3 hashtag chủ đề")
            if missing_parts:
                tips.append(
                    Recommendation(
                        title="Làm giàu phần mô tả video",
                        detail="Nên bổ sung " + ", ".join(missing_parts) + " để tăng độ hoàn thiện SEO và giữ chân người xem.",
                        priority="medium",
                    )
                )

        # 5. Duration signal
        if "duration_sec" in neg_names:
            dur = int(ctx["duration_sec"])
            tips.append(
                Recommendation(
                    title="Rà soát thời lượng video theo định dạng",
                    detail=(
                        f"Thời lượng {_format_duration(dur)} đang kéo điểm SHAP giảm. Hãy cân nhắc cắt gọn nhịp mở đầu "
                        "hoặc tách thành định dạng Shorts (< 60s) / video chuẩn (8–18 phút) tùy danh mục."
                    ),
                    priority="high",
                )
            )

        # 6. Positive reinforcement if already strong
        if probability >= threshold and len(tips) < 2:
            tips.append(
                Recommendation(
                    title="Cấu hình phát hành đã tối ưu — tập trung vào Thumbnail & 30 giây đầu",
                    detail=(
                        f"Xác suất Viral ({probability * 100:.1f}%) vượt ngưỡng phân loại ({threshold * 100:.1f}%). "
                        "Hãy kiểm tra thêm độ tương phản ảnh bìa và hook 30 giây đầu để tối đa hóa tỷ lệ giữ chân."
                    ),
                    priority="low",
                )
            )

        return tips[:4]

    @staticmethod
    def _compute_tier(probability: float, threshold: float) -> str:
        if probability >= max(0.45, threshold + 0.20):
            return "Rất cao"
        if probability >= threshold:
            return "Cao"
        if probability >= threshold * 0.65:
            return "Trung bình"
        return "Thấp"

    def predict(self, req: PredictRequest) -> PredictResponse:
        if not self.is_loaded:
            raise RuntimeError("Mô hình chưa được nạp vào bộ nhớ.")

        t0 = time.perf_counter()
        X_df, ctx = self._build_dataframe(req)

        # Single-pass transform reused for both multi-seed probability inference and averaged TreeSHAP
        models, X_tr, names = self._transform_once(X_df)
        raw_prob = float(np.mean([m.predict_proba(X_tr)[0, 1] for m in models]))
        prob = self._apply_calibrator(raw_prob)
        prediction = 1 if prob >= self.threshold else 0
        label = "Viral Hit" if prediction == 1 else "Normal"
        confidence = prob if prediction == 1 else (1.0 - prob)

        vals, base_value = self._compute_contributions(models, names, X_tr)
        top_features: list[FeatureContribution] = []
        if len(vals) > 0:
            order = np.argsort(np.abs(vals))[::-1]
            # Extract row values once for TF-IDF presence detection
            if sp.issparse(X_tr):
                row_map = dict(zip(X_tr.indices.tolist(), X_tr.data.tolist()))
            else:
                row_arr = np.asarray(X_tr).ravel()
                row_map = {i: float(v) for i, v in enumerate(row_arr)}

            for idx in order:
                if len(top_features) >= req.top_k:
                    break
                contrib = float(vals[idx])
                if abs(contrib) < 1e-6:
                    break
                feat_name = names[idx]
                x_val = row_map.get(int(idx), 0.0)
                top_features.append(self._format_feature(feat_name, contrib, ctx, x_val))

        recommendations = self._build_recommendations(ctx, top_features, prob, self.threshold)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PredictResponse(
            prediction=prediction,  # type: ignore[arg-type]
            label=label,  # type: ignore[arg-type]
            probability=round(prob, 4),
            viral_probability=round(prob, 4),
            confidence=round(confidence, 4),
            threshold=round(self.threshold, 4),
            potential_tier=self._compute_tier(prob, self.threshold),  # type: ignore[arg-type]
            base_value=round(base_value, 4),
            top_features=top_features,
            recommendations=recommendations,
            latency_ms=latency_ms,
            model_name=self.model_name,
        )
