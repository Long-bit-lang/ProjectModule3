"""Tạo đặc trưng cho mô hình LightGBM.

Đầu vào : DataFrame dữ liệu thô.
Đầu ra  : ma trận thưa = đặc trưng dạng bảng + TF-IDF N-grams.
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

POST_PUBLISH_LEAKAGE_COLS = [
    "view_count", "like_count", "comment_count", "channel_median_views",
    "viral_ratio", "viral_score_log", "engagement_rate", "is_viral",
]
TARGET = "is_viral"

MISSING_COLS = ["tags", "description", "default_audio_language", "topic_categories"]
NUM_COLS = [
    "duration_sec", "tag_count", "channel_subscribers", "channel_total_views",
    "channel_video_count", "desc_full_char_len", "desc_full_word_count",
    "desc_url_count", "desc_hashtag_count", "desc_has_timestamps",
]
CAT_COLS = [
    "category_name", "channel_country", "default_language", "default_audio_language",
    "dimension", "definition", "caption", "licensed_content", "made_for_kids",
]
CHANNEL_COLS = ["channel_subscribers", "channel_total_views",
                "channel_video_count", "channel_age_days"]

REQUIRED_INPUT_COLS = sorted(set(
    ["title", "tags", "description", "topic_categories",
     "published_at", "channel_published_at"] + NUM_COLS + CAT_COLS))


def clean_text(s):
    s = str(s).lower()
    s = re.sub(r"http\S+|www\.\S+", " ", s)   
    s = re.sub(r"#\w+", " ", s)              
    s = re.sub(r"[^\w\s]", " ", s)            
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tabular_columns(use_channel=True):
    cols = (["hour", "weekday", "channel_age_days"] + NUM_COLS
            + ["title_len", "title_has_digit", "title_upper_ratio"]
            + [f"{c}_missing" for c in MISSING_COLS] + CAT_COLS)
    if not use_channel:
        cols = [c for c in cols if c not in CHANNEL_COLS]
    return cols


def categorical_indices(use_channel=True):
    """Vị trí các cột category trong ma trận đặc trưng (để LightGBM xử lý native)."""
    cols = tabular_columns(use_channel)
    return [cols.index(c) for c in CAT_COLS]


class LGBMFeatureBuilder(BaseEstimator, TransformerMixin):
    """Dữ liệu thô -> ma trận đặc trưng. Mọi thứ 'học' (bảng mã category, TF-IDF)
    chỉ được fit trên dữ liệu đưa vào fit()."""

    def __init__(self, use_channel=True, title_max=5000, desc_max=5000, tags_max=2000):
        self.use_channel = use_channel
        self.title_max = title_max
        self.desc_max = desc_max
        self.tags_max = tags_max

    def _prep(self, X):
        df = X.copy()
        for c in MISSING_COLS:
            if c not in df.columns:
                df[c] = np.nan
            is_empty = df[c].isna() | (df[c].astype(str).str.strip() == "")
            df[f"{c}_missing"] = is_empty.astype(int)
            if c == "default_audio_language":
                df.loc[is_empty, c] = "unknown"
        for c in ["title", "tags", "description", "topic_categories"]:
            df[c] = df[c].fillna("").astype(str)
        for c in ["title", "description", "tags"]:
            df[c + "_clean"] = df[c].apply(clean_text)
        return df

    def _tabular(self, df, fit=False):
        out = pd.DataFrame(index=df.index)
        pub = pd.to_datetime(df["published_at"], format="ISO8601", utc=True)
        ch_pub = pd.to_datetime(df["channel_published_at"], format="ISO8601", utc=True)
        local = pub.dt.tz_convert("Asia/Ho_Chi_Minh")
        out["hour"] = local.dt.hour
        out["weekday"] = local.dt.day_of_week
        out["channel_age_days"] = (pub - ch_pub).dt.days

        for c in NUM_COLS:
            out[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

        title = df["title"]
        out["title_len"] = title.str.len()
        out["title_has_digit"] = title.str.contains(r"\d").astype(int)
        out["title_upper_ratio"] = title.apply(
            lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1))

        for c in MISSING_COLS:
            out[f"{c}_missing"] = df[f"{c}_missing"]

        for c in CAT_COLS:
            s = df[c].fillna("unknown").astype(str)
            if fit:
                self.cats_[c] = pd.Categorical(s).categories     
            codes = pd.Categorical(s, categories=self.cats_[c]).codes.astype(float)
            codes[codes == -1] = np.nan                         
            out[c] = codes
        return out[tabular_columns(self.use_channel)]

    def fit(self, X, y=None):
        df = self._prep(X)
        self.cats_ = {}
        tab = self._tabular(df, fit=True)
        self.tfidf_title_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                            max_features=self.title_max,
                                            sublinear_tf=True).fit(df["title_clean"])
        self.tfidf_desc_ = TfidfVectorizer(ngram_range=(1, 2), min_df=5,
                                           max_features=self.desc_max,
                                           sublinear_tf=True).fit(df["description_clean"])
        self.tfidf_tags_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                           max_features=self.tags_max,
                                           sublinear_tf=True).fit(df["tags_clean"])
        self.n_tabular_ = tab.shape[1]
        self.tabular_names_ = list(tab.columns)
        self.feature_names_ = (
            self.tabular_names_
            + ["title_" + t for t in self.tfidf_title_.get_feature_names_out()]
            + ["desc_" + t for t in self.tfidf_desc_.get_feature_names_out()]
            + ["tags_" + t for t in self.tfidf_tags_.get_feature_names_out()])
        return self

    def transform(self, X):
        df = self._prep(X)
        tab = self._tabular(df)
        return sp.hstack([
            sp.csr_matrix(tab.values.astype(np.float32)),
            self.tfidf_title_.transform(df["title_clean"]),
            self.tfidf_desc_.transform(df["description_clean"]),
            self.tfidf_tags_.transform(df["tags_clean"]),
        ]).tocsr()