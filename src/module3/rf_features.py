"""Bộ trích xuất & chọn lọc đặc trưng cho mô hình Random Forest (Track 1).

Thiết kế phù hợp với bản chất thuật toán Bagging (RandomForestClassifier):
- Bắt buộc xử lý triệt để toàn bộ giá trị thiếu (Imputer median + cờ has_*).
- Loại bỏ hoàn toàn cột hậu nghiệm (leakage) và cột định danh (kể cả channel_title).
- Gom nhóm biến phân loại hiếm (fit trên Train) + One-Hot & Frequency Encoding.
- Nén ma trận TF-IDF văn bản (title + description + tags) xuống đặc trưng dày đặc bằng
  TruncatedSVD (tránh loãng feature khi RF chọn ngẫu nhiên max_features ở mỗi nút chia).
- Hỗ trợ chọn lọc đặc trưng (top_k theo Mutual Information nếu cần) và đóng gói gọn trong Pipeline.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

POST_PUBLISH_LEAKAGE_COLS = [
    "view_count",
    "like_count",
    "comment_count",
    "channel_median_views",
    "viral_ratio",
    "viral_score_log",
    "engagement_rate",
    "is_viral",
]

DROP_ID_COLS = [
    "video_id",
    "channel_id",
    "channel_title",
    "channel_custom_url",
    "thumbnail_url",
    "duration_iso",
    "crawled_at",
    "category_id",
]

TARGET = "is_viral"

RARE_GROUP_COLS = [
    "category_name",
    "channel_country",
    "default_language",
    "default_audio_language",
]

OHE_CAT_COLS = [
    "category_name",
    "channel_country",
    "default_language",
    "default_audio_language",
    "definition",
]

BOOL_COLS = ["caption", "licensed_content", "made_for_kids"]

NUM_RAW_COLS = [
    "duration_sec",
    "tag_count",
    "channel_subscribers",
    "channel_total_views",
    "channel_video_count",
    "desc_full_char_len",
    "desc_full_word_count",
    "desc_url_count",
    "desc_hashtag_count",
    "desc_has_timestamps",
]

REQUIRED_INPUT_COLS = sorted(
    set(
        [
            "title",
            "description",
            "tags",
            "topic_categories",
            "published_at",
            "channel_published_at",
        ]
        + NUM_RAW_COLS
        + OHE_CAT_COLS
        + BOOL_COLS
    )
)


def clean_text(s: object) -> str:
    text = str(s).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class RFFeatureBuilder(BaseEstimator, TransformerMixin):
    """Biến đổi DataFrame thô thành ma trận đặc trưng dày đặc (dense float32) cho Random Forest."""

    def __init__(
        self,
        min_cat_count: int = 50,
        svd_title: int = 12,
        svd_desc: int = 12,
        svd_tags: int = 8,
        random_state: int = 42,
    ) -> None:
        self.min_cat_count = min_cat_count
        self.svd_title = svd_title
        self.svd_desc = svd_desc
        self.svd_tags = svd_tags
        self.random_state = random_state

    def _build_base_frames(
        self, X: pd.DataFrame, fit: bool = False
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        df = X.copy()

        # 1. Cờ dữ liệu thiếu (bắt cả NaN lẫn chuỗi rỗng "" từ Web App)
        flag_df = pd.DataFrame(index=df.index)
        for src_col, flag_name in [
            ("tags", "has_tags"),
            ("description", "has_description"),
            ("topic_categories", "has_topic_categories"),
            ("default_audio_language", "has_audio_language"),
        ]:
            if src_col in df.columns:
                raw_s = df[src_col]
                is_present = raw_s.notna() & (raw_s.astype(str).str.strip() != "")
                flag_df[flag_name] = is_present.astype(np.float32)
            else:
                df[src_col] = np.nan
                flag_df[flag_name] = np.float32(0.0)

        # 2. Chuẩn bị cột văn bản
        for c in ["title", "description", "tags", "topic_categories"]:
            if c not in df.columns:
                df[c] = ""
            df[c] = df[c].fillna("").astype(str).str.strip()

        # 3. Cột phân loại & gom nhóm hiếm (chỉ học trên Train)
        cat_df = pd.DataFrame(index=df.index)
        for c in OHE_CAT_COLS:
            s = df[c].fillna("unknown").astype(str).str.strip()
            s = s.where(s != "", "unknown")
            if c in RARE_GROUP_COLS:
                if fit:
                    counts = s.value_counts()
                    self.valid_cats_[c] = set(counts[counts >= self.min_cat_count].index)
                    self.cat_freq_[c] = (counts / max(len(s), 1)).to_dict()
                s_grouped = s.where(s.isin(self.valid_cats_[c]), "Other")
                cat_df[c] = s_grouped
            else:
                cat_df[c] = s

        # 4. Cột số + Imputation bằng median tập Train
        num_df = pd.DataFrame(index=df.index)
        for c in NUM_RAW_COLS:
            vals = pd.to_numeric(df[c], errors="coerce").astype(float)
            if fit:
                med = float(vals.median()) if vals.notna().any() else 0.0
                self.num_medians_[c] = med
            vals = vals.fillna(self.num_medians_[c]).clip(lower=0.0)
            num_df[c] = vals

        num_df["duration_sec"] = num_df["duration_sec"].clip(lower=1.0)

        # 5. Cột boolean -> 0/1
        for c in BOOL_COLS:
            if c in df.columns:
                raw_b = df[c]
                if raw_b.dtype == bool:
                    num_df[c] = raw_b.astype(float)
                else:
                    num_df[c] = (
                        raw_b.astype(str)
                        .str.lower()
                        .isin(["true", "1", "1.0", "yes"])
                        .astype(float)
                    )
            else:
                num_df[c] = 0.0

        # 6. Đặc trưng thời gian (giờ Việt Nam, không leakage)
        pub = pd.to_datetime(df["published_at"], format="mixed", utc=True, errors="coerce")
        ch_pub = pd.to_datetime(
            df["channel_published_at"], format="mixed", utc=True, errors="coerce"
        )
        local = pub.dt.tz_convert("Asia/Ho_Chi_Minh")
        hour = local.dt.hour.fillna(18).astype(float)
        dow = local.dt.day_of_week.fillna(0).astype(float)

        num_df["publish_hour"] = hour
        num_df["publish_dayofweek"] = dow
        num_df["is_weekend"] = (dow >= 5).astype(float)
        num_df["is_prime_time"] = (
            ((hour >= 11) & (hour <= 13)) | ((hour >= 18) & (hour <= 23))
        ).astype(float)

        ch_age = (pub - ch_pub).dt.total_seconds() / 86400.0
        if fit:
            self.ch_age_median_ = float(ch_age.median()) if ch_age.notna().any() else 365.0
        num_df["channel_age_days"] = ch_age.fillna(self.ch_age_median_).clip(lower=1.0)

        # 7. Đặc trưng tâm lý tiêu đề & cấu trúc nội dung
        title = df["title"]
        num_df["title_len"] = title.str.len().astype(float)
        num_df["title_word_count"] = title.str.split().str.len().astype(float)
        num_df["title_has_digit"] = title.str.contains(r"\d", regex=True).astype(float)
        num_df["title_upper_ratio"] = title.apply(
            lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1)
        ).astype(float)
        num_df["title_exclamations"] = title.str.count("!").astype(float)
        num_df["title_questions"] = title.str.count(r"\?").astype(float)
        num_df["title_has_brackets"] = title.str.contains(r"[\[\]\(\)\|]", regex=True).astype(
            float
        )

        # Số chủ đề Wikipedia gắn sẵn (0 nếu thiếu)
        num_df["topic_count"] = (
            df["topic_categories"]
            .apply(lambda s: 0 if not s else len([x for x in s.split("|") if x.strip()]))
            .astype(float)
        )

        # 8. Đặc trưng biến đổi phi tuyến & tỷ lệ (giúp RF phân tách sắc nét hơn)
        dur = num_df["duration_sec"]
        subs = num_df["channel_subscribers"]
        tviews = num_df["channel_total_views"]
        vcount = num_df["channel_video_count"]

        num_df["log_duration"] = np.log1p(dur)
        num_df["is_shorts"] = (dur <= 60.0).astype(float)
        num_df["is_mid_form"] = ((dur >= 480.0) & (dur <= 1800.0)).astype(float)
        num_df["log_subscribers"] = np.log1p(subs)
        num_df["log_channel_views"] = np.log1p(tviews)
        num_df["channel_views_per_video"] = np.log1p(tviews / (vcount + 1.0))
        num_df["channel_views_per_sub"] = np.log1p(tviews / (subs + 100.0))
        num_df["channel_upload_freq"] = vcount / (num_df["channel_age_days"] / 30.0 + 1.0)
        num_df["tags_per_title_word"] = num_df["tag_count"] / (num_df["title_word_count"] + 1.0)
        num_df["desc_words_per_min"] = num_df["desc_full_word_count"] / (dur / 60.0 + 1.0)

        # Frequency Encoding cho các biến phân loại có nhiều giá trị
        for c in RARE_GROUP_COLS:
            s_raw = df[c].fillna("unknown").astype(str).str.strip()
            num_df[f"{c}_freq"] = s_raw.map(self.cat_freq_[c]).fillna(0.0).astype(float)

        # Ghép thêm 4 cờ thiếu dữ liệu
        for col in flag_df.columns:
            num_df[col] = flag_df[col].astype(float)

        text_df = pd.DataFrame(
            {
                "title_clean": df["title"].apply(clean_text),
                "desc_clean": df["description"].apply(clean_text),
                "tags_clean": df["tags"].apply(clean_text),
            },
            index=df.index,
        )
        return num_df, cat_df, text_df

    def fit(self, X: pd.DataFrame, y=None):
        self.valid_cats_: dict[str, set[str]] = {}
        self.cat_freq_: dict[str, dict[str, float]] = {}
        self.num_medians_: dict[str, float] = {}
        self.ch_age_median_: float = 365.0

        num_df, cat_df, text_df = self._build_base_frames(X, fit=True)
        self.num_names_ = list(num_df.columns)

        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe_.fit(cat_df)
        self.ohe_names_ = list(self.ohe_.get_feature_names_out(OHE_CAT_COLS))

        self.tfidf_title_ = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=4000, sublinear_tf=True
        )
        X_tt = self.tfidf_title_.fit_transform(text_df["title_clean"])
        self.svd_title_model_ = TruncatedSVD(
            n_components=self.svd_title, random_state=self.random_state
        ).fit(X_tt)

        self.tfidf_desc_ = TfidfVectorizer(
            ngram_range=(1, 2), min_df=5, max_features=4000, sublinear_tf=True
        )
        X_td = self.tfidf_desc_.fit_transform(text_df["desc_clean"])
        self.svd_desc_model_ = TruncatedSVD(
            n_components=self.svd_desc, random_state=self.random_state
        ).fit(X_td)

        self.tfidf_tags_ = TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=2000, sublinear_tf=True
        )
        X_tg = self.tfidf_tags_.fit_transform(text_df["tags_clean"])
        self.svd_tags_model_ = TruncatedSVD(
            n_components=self.svd_tags, random_state=self.random_state
        ).fit(X_tg)

        self.svd_names_ = (
            [f"title_svd_{i}" for i in range(self.svd_title)]
            + [f"desc_svd_{i}" for i in range(self.svd_desc)]
            + [f"tags_svd_{i}" for i in range(self.svd_tags)]
        )
        self.feature_names_ = self.num_names_ + self.ohe_names_ + self.svd_names_
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        num_df, cat_df, text_df = self._build_base_frames(X, fit=False)

        num_arr = np.nan_to_num(num_df[self.num_names_].values.astype(np.float32), nan=0.0)
        ohe_arr = self.ohe_.transform(cat_df).astype(np.float32)

        svd_t = self.svd_title_model_.transform(
            self.tfidf_title_.transform(text_df["title_clean"])
        ).astype(np.float32)
        svd_d = self.svd_desc_model_.transform(
            self.tfidf_desc_.transform(text_df["desc_clean"])
        ).astype(np.float32)
        svd_g = self.svd_tags_model_.transform(
            self.tfidf_tags_.transform(text_df["tags_clean"])
        ).astype(np.float32)

        return np.hstack([num_arr, ohe_arr, svd_t, svd_d, svd_g]).astype(np.float32)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.feature_names_)

