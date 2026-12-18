"""Kiểm thử lớp dữ liệu dùng chung.  Chạy:  uv run python tests/test_shared_data.py"""
import numpy as np
import pandas as pd

from module3.channel_history import HIST_COLS, HIST_EXTRA_COLS, compute_channel_history
from module3.evaluation import group_splits, load_fold_map
from module3.shared_data import (EVAL_META_COLS, FORBIDDEN_COLS, assert_feature_columns, attach_side_features,
                                 load_eval_meta, load_split)
from module3.view_history import VIEW_HIST_COLS, compute_view_history


def _full():
    return pd.concat([load_split("train"), load_split("test")], ignore_index=True)


def _same(a, b):
    a, b = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    return bool(((a == b) | (np.isnan(a) & np.isnan(b))).all())


def test_hand_computed_channel():
    df = pd.DataFrame({
        "video_id": list("abcd"), "channel_id": "c",
        "published_at": ["2026-01-01T00:00:00Z", "2026-01-03T00:00:00Z", "2026-01-03T00:00:00Z", "2026-01-07T00:00:00Z"],
        "duration_sec": [100, 100, 400, 100], "title": ["x"] * 4, "tag_count": [1, 2, 3, 4],
    })
    h = compute_channel_history(df).set_index("video_id")
    assert h.loc["a", HIST_COLS].isna().all()                       # không có video trước
    assert h.loc["b", "hist_n"] == 1 and h.loc["c", "hist_n"] == 1  # b, c trùng giờ: không nhìn thấy nhau
    assert abs(h.loc["b", "h_gap_days"] - 2) < 1e-9 and abs(h.loc["d", "h_gap_days"] - 4) < 1e-9
    assert abs(h.loc["d", "h_gap_med"] - 2) < 1e-9                  # chỉ một khoảng cách trước đó (2 ngày)
    assert abs(h.loc["d", "h_logdur_med"] - np.log1p(100)) < 1e-9   # trung vị của 100, 100, 400
    assert abs(h.loc["c", "h_logdur_dev"] - (np.log1p(400) - np.log1p(100))) < 1e-9


def test_no_look_ahead():
    """Xóa mọi video đăng SAU một mốc thì đặc trưng của các video còn lại không được đổi."""
    full = _full()
    pub = pd.to_datetime(full["published_at"], format="ISO8601", utc=True)
    cut = pub.groupby(full["channel_id"]).transform(lambda s: s.quantile(0.6, interpolation="lower"))
    kept = full[pub <= cut]
    for fn, cols in ((compute_channel_history, HIST_COLS + HIST_EXTRA_COLS), (compute_view_history, VIEW_HIST_COLS)):
        a = fn(full).set_index("video_id").loc[kept["video_id"], cols]
        b = fn(kept).set_index("video_id").loc[kept["video_id"], cols]
        assert _same(a, b), fn.__name__


def test_view_history_ignores_own_counts():
    full = _full()
    changed = full.copy()
    newest = changed.groupby("channel_id")["published_at"].idxmax()
    changed.loc[newest, "view_count"] *= 50
    a = compute_view_history(full).set_index("video_id").loc[full.loc[newest, "video_id"], VIEW_HIST_COLS]
    b = compute_view_history(changed).set_index("video_id").loc[full.loc[newest, "video_id"], VIEW_HIST_COLS]
    assert _same(a, b)


def test_loader_and_guards():
    raw = pd.read_csv("data/raw/youtube_train.csv", usecols=["video_id", "is_viral"])
    df = load_split("train")
    assert (df["video_id"] == raw["video_id"]).all() and (df["is_viral"] == raw["is_viral"]).all()
    once = attach_side_features(df, views=True)
    twice = attach_side_features(once, views=True)
    assert list(once.columns) == list(twice.columns) and (once.index == df.index).all()
    assert not np.isinf(once[HIST_COLS + VIEW_HIST_COLS].to_numpy(dtype=float)).any()
    meta = load_eval_meta(df)
    assert list(meta.columns) == EVAL_META_COLS and len(meta) == len(df)
    for bad in (FORBIDDEN_COLS[0], "channel_id", "hist_n", "is_viral_fmt", "published_at"):
        try:
            assert_feature_columns(HIST_COLS + [bad])
        except ValueError:
            continue
        raise AssertionError(f"{bad} lẽ ra phải bị chặn")
    assert_feature_columns(HIST_COLS + VIEW_HIST_COLS)


def test_folds_fixed_by_channel():
    df = load_split("train")
    fm = load_fold_map()
    assert set(df["channel_id"]) <= set(fm.index) and len(fm) == 223
    vid = df["video_id"].to_numpy()
    full_map = {v: k for k, (_, va) in enumerate(group_splits(df["channel_id"], fm)) for v in vid[va]}
    sub = df.sample(frac=0.7, random_state=1)
    for k, (tr, va) in enumerate(group_splits(sub["channel_id"], fm)):
        assert all(full_map[v] == k for v in sub["video_id"].to_numpy()[va])           # lọc dòng không đổi fold
        assert not set(sub["channel_id"].to_numpy()[tr]) & set(sub["channel_id"].to_numpy()[va])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
