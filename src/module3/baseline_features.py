"""Bộ trích xuất đặc trưng chuẩn hóa cho nhánh Baseline (Dummy & LogisticRegression).

Đầu vào : DataFrame dữ liệu thô (chỉ dùng đặc trưng trước khi đăng video, không leakage).
Đầu ra  : Ma trận thưa gồm đặc trưng bảng đã chuẩn hóa (StandardScaler + OneHotEncoder)
          ghép với TF-IDF N-grams từ title, description, tags.
Mọi bộ biến đổi (Imputer, Scaler, OneHotEncoder, TfidfVectorizer) chỉ được fit() trên tập Train.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
TARGET = "is_viral"

MISSING_COLS = ["tags", "description", "default_audio_language", "topic_categories"]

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

CAT_COLS = [
    "category_name",
    "channel_country",
    "default_language",
    "default_audio_language",
    "dimension",
    "definition",
    "caption",
    "licensed_content",
    "made_for_kids",
]

NUM_DERIVED_COLS = (
    ["hour", "weekday", "channel_age_days"]
    + NUM_RAW_COLS
    + ["title_len", "title_has_digit", "title_upper_ratio"]
    + [f"{c}_missing" for c in MISSING_COLS]
)


def clean_text(s: object) -> str:
    text = str(s).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"#\w+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class BaselineFeatureBuilder(BaseEstimator, TransformerMixin):
    """Biến đổi dữ liệu thô thành ma trận chuẩn hóa cho mô hình tuyến tính Baseline."""

    def __init__(
        self,
        title_max: int = 5000,
        desc_max: int = 5000,
        tags_max: int = 2000,
    ) -> None:
        self.title_max = title_max
        self.desc_max = desc_max
        self.tags_max = tags_max

    def _build_intermediate(self, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = X.copy()
        for c in MISSING_COLS:
            if c not in df.columns:
                df[c] = np.nan
            is_empty = df[c].isna() | (df[c].astype(str).str.strip() == "")
            df[f"{c}_missing"] = is_empty.astype(int)
            if c == "default_audio_language":
                df.loc[is_empty, c] = "unknown"

        for c in ["title", "tags", "description", "topic_categories"]:
            if c not in df.columns:
                df[c] = ""
            df[c] = df[c].fillna("").astype(str)

        tab = pd.DataFrame(index=df.index)
        pub = pd.to_datetime(df["published_at"], format="ISO8601", utc=True)
        ch_pub = pd.to_datetime(df["channel_published_at"], format="ISO8601", utc=True)
        local = pub.dt.tz_convert("Asia/Ho_Chi_Minh")
        tab["hour"] = local.dt.hour
        tab["weekday"] = local.dt.day_of_week
        tab["channel_age_days"] = (pub - ch_pub).dt.days

        for c in NUM_RAW_COLS:
            tab[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

        title = df["title"]
        tab["title_len"] = title.str.len()
        tab["title_has_digit"] = title.str.contains(r"\d").astype(int)
        tab["title_upper_ratio"] = title.apply(
            lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1)
        )

        for c in MISSING_COLS:
            tab[f"{c}_missing"] = df[f"{c}_missing"]

        for c in CAT_COLS:
            tab[c] = df[c].fillna("unknown").astype(str)

        text_df = pd.DataFrame(
            {
                "title_clean": df["title"].apply(clean_text),
                "description_clean": df["description"].apply(clean_text),
                "tags_clean": df["tags"].apply(clean_text),
            },
            index=df.index,
        )
        return tab, text_df

    def fit(self, X: pd.DataFrame, y=None):
        tab, text_df = self._build_intermediate(X)

        self.tabular_pre_ = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    NUM_DERIVED_COLS,
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=20),
                    CAT_COLS,
                ),
            ],
            remainder="drop",
        )
        self.tabular_pre_.fit(tab)

        self.tfidf_title_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=self.title_max,
            sublinear_tf=True,
        ).fit(text_df["title_clean"])

        self.tfidf_desc_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=5,
            max_features=self.desc_max,
            sublinear_tf=True,
        ).fit(text_df["description_clean"])

        self.tfidf_tags_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=self.tags_max,
            sublinear_tf=True,
        ).fit(text_df["tags_clean"])

        self.feature_names_ = (
            list(self.tabular_pre_.get_feature_names_out())
            + ["title_" + t for t in self.tfidf_title_.get_feature_names_out()]
            + ["desc_" + t for t in self.tfidf_desc_.get_feature_names_out()]
            + ["tags_" + t for t in self.tfidf_tags_.get_feature_names_out()]
        )
        return self

    def transform(self, X: pd.DataFrame):
        tab, text_df = self._build_intermediate(X)
        return sp.hstack(
            [
                self.tabular_pre_.transform(tab),
                self.tfidf_title_.transform(text_df["title_clean"]),
                self.tfidf_desc_.transform(text_df["description_clean"]),
                self.tfidf_tags_.transform(text_df["tags_clean"]),
            ]
        ).tocsr()
