"""Tính các đặc trưng lịch sử kênh (Channel History Features) không rò rỉ dữ liệu.

Nguyên tắc chống Data Leakage:
- Mọi đặc trưng cho video tại thời điểm t chỉ được tính từ các video của cùng kênh
  đã đăng TRƯỚC thời điểm đó (sắp xếp tăng dần theo `published_at` và luôn `shift()`).
- Khi tính cho tập Train + Test của bài toán "kênh đã biết", gộp cả hai tập để
  không bị thiếu lịch sử, nhưng tuyệt đối không sử dụng nhãn (`is_viral`) hay
  thông tin tương lai.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

HIST_COLS = [
    "h_n_prev",
    "h_gap_days",
    "h_gap_med",
    "h_gap_ratio",
    "h_logdur_med",
    "h_logdur_dev",
    "h_title_len_med",
    "h_title_len_dev",
    "h_tag_count_med",
    "h_tag_count_dev",
    "h_short_share",
    "h_same_hour_share",
    "h_uploads_30d",
]

VIEW_HIST_COLS = [
    "v_prev_med_logviews",
    "v_prev10_med_logviews",
    "v_trend",
]


def _same_hour_share_per_channel(hours: np.ndarray) -> np.ndarray:
    """Tính tỷ lệ video trước đó của cùng kênh đăng cùng khung giờ."""
    n = len(hours)
    out = np.full(n, np.nan, dtype=float)
    counts: dict[int, int] = {}
    for i, h in enumerate(hours):
        h_int = int(h)
        if i > 0:
            out[i] = counts.get(h_int, 0) / i
        counts[h_int] = counts.get(h_int, 0) + 1
    return out


def _uploads_30d_per_channel(pub_sec: np.ndarray) -> np.ndarray:
    """Đếm số video của cùng kênh đã đăng trong 30 ngày trước video hiện tại."""
    n = len(pub_sec)
    out = np.zeros(n, dtype=float)
    window = 30.0 * 86400.0
    left = 0
    for i in range(n):
        t_i = pub_sec[i]
        while left < i and (t_i - pub_sec[left]) > window:
            left += 1
        out[i] = float(i - left)
    return out


def add_channel_history_features(
    df: pd.DataFrame,
    include_view_history: bool = False,
) -> pd.DataFrame:
    """Thêm 13 cột lịch sử metadata `h_*` (và tùy chọn 3 cột `v_*`) vào DataFrame.

    Giữ nguyên thứ tự dòng ban đầu của `df`.
    """
    work = df.copy()
    work["_orig_idx"] = np.arange(len(work))

    pub = pd.to_datetime(work["published_at"], format="ISO8601", utc=True)
    work["_pub"] = pub
    sort_cols = ["channel_id", "_pub"]
    if "video_id" in work.columns:
        sort_cols.append("video_id")
    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    gb = work.groupby("channel_id", sort=False)

    # 1. Số video trước đó & khoảng cách thời gian giữa các lần đăng
    work["h_n_prev"] = gb.cumcount().astype(float)
    work["h_gap_days"] = gb["_pub"].diff().dt.total_seconds() / 86400.0
    work["h_gap_med"] = gb["h_gap_days"].transform(
        lambda s: s.shift().expanding().median()
    )
    work["h_gap_ratio"] = work["h_gap_days"] / work["h_gap_med"].replace(0.0, np.nan)

    # 2. Độ lệch thời lượng (log1p), độ dài tiêu đề, số lượng tag so với trung vị lịch sử
    work["_logdur"] = np.log1p(pd.to_numeric(work["duration_sec"], errors="coerce").clip(lower=0))
    med_logdur = gb["_logdur"].transform(lambda s: s.shift().expanding().median())
    work["h_logdur_med"] = med_logdur
    work["h_logdur_dev"] = work["_logdur"] - med_logdur

    work["_title_len"] = work["title"].fillna("").astype(str).str.len().astype(float)
    med_title = gb["_title_len"].transform(lambda s: s.shift().expanding().median())
    work["h_title_len_med"] = med_title
    work["h_title_len_dev"] = work["_title_len"] - med_title

    work["_tag_count"] = pd.to_numeric(work["tag_count"], errors="coerce").astype(float)
    med_tag = gb["_tag_count"].transform(lambda s: s.shift().expanding().median())
    work["h_tag_count_med"] = med_tag
    work["h_tag_count_dev"] = work["_tag_count"] - med_tag

    # 3. Tỷ lệ video ngắn (<= 60s) trong các video trước đó
    work["_is_short"] = (
        pd.to_numeric(work["duration_sec"], errors="coerce") <= 60
    ).astype(float)
    work["h_short_share"] = gb["_is_short"].transform(
        lambda s: s.shift().expanding().mean()
    )

    # 4. Tỷ lệ video trước đó đăng cùng giờ (giờ Việt Nam đồng nhất với LGBMFeatureBuilder)
    work["_hour"] = work["_pub"].dt.tz_convert("Asia/Ho_Chi_Minh").dt.hour.to_numpy()
    work["h_same_hour_share"] = gb["_hour"].transform(
        lambda s: _same_hour_share_per_channel(s.to_numpy())
    )

    # 5. Số video đăng trong 30 ngày trước đó
    work["_pub_sec"] = (work["_pub"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    work["h_uploads_30d"] = gb["_pub_sec"].transform(
        lambda s: _uploads_30d_per_channel(s.to_numpy())
    )

    # 6. Nhóm lượt xem lịch sử (CHỈ dùng cho thí nghiệm phụ riêng)
    if include_view_history:
        work["_logviews"] = np.log1p(
            pd.to_numeric(work["view_count"], errors="coerce").clip(lower=0)
        )
        prev_med = gb["_logviews"].transform(lambda s: s.shift().expanding().median())
        prev10_med = gb["_logviews"].transform(
            lambda s: s.shift().rolling(window=10, min_periods=1).median()
        )
        work["v_prev_med_logviews"] = prev_med
        work["v_prev10_med_logviews"] = prev10_med
        work["v_trend"] = prev10_med - prev_med

    helper_cols = [
        "_pub", "_logdur", "_title_len", "_tag_count",
        "_is_short", "_hour", "_pub_sec", "_logviews",
    ]
    work = work.drop(columns=[c for c in helper_cols if c in work.columns])
    work = work.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return work


def add_channel_history_to_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    include_view_history: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Gộp Train + Test để tính lịch sử kênh rồi tách lại đúng thứ tự ban đầu."""
    combined = pd.concat(
        [
            train_df.assign(_split_part="train", _split_row=np.arange(len(train_df))),
            test_df.assign(_split_part="test", _split_row=np.arange(len(test_df))),
        ],
        ignore_index=True,
    )
    enriched = add_channel_history_features(
        combined, include_view_history=include_view_history
    )

    out_train = (
        enriched[enriched["_split_part"] == "train"]
        .sort_values("_split_row")
        .drop(columns=["_split_part", "_split_row"])
        .reset_index(drop=True)
    )
    out_test = (
        enriched[enriched["_split_part"] == "test"]
        .sort_values("_split_row")
        .drop(columns=["_split_part", "_split_row"])
        .reset_index(drop=True)
    )
    return out_train, out_test
