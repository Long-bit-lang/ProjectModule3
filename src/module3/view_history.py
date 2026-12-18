"""Đặc trưng "thành tích quá khứ" của kênh từ LƯỢT XEM (v_*) — nhóm TÙY CHỌN, dùng chung cho mọi track.

Mỗi đặc trưng của một video chỉ được tính từ các video CÙNG KÊNH đã đăng TRƯỚC nó ít nhất
LAG_DAYS ngày (mặc định 14), dùng view_count của các video đó. Không đọc cột nhãn nào
(is_viral, viral_ratio, channel_median_views, ...) và không dùng view_count của chính video.

Vì sao phải trễ 14 ngày: view_count trong dữ liệu là số lúc crawl (đã "chín"), còn lúc Web App
dự đoán thì các video vừa đăng mới có vài ngày lượt xem. Chỉ dùng video đã đăng >= 14 ngày để
giá trị lúc train và lúc serve gần nhau. Độ lệch còn lại CHƯA đo được từ một lần crawl duy nhất,
nên nhóm này là tùy chọn và chỉ dùng được khi backend gọi được YouTube Data API.

Dùng trong notebook:
    from module3.view_history import attach_view_history, VIEW_HIST_COLS
    train_df = attach_view_history(train_df)      # thêm VIEW_HIST_COLS; NaN nếu thiếu lịch sử

Dùng trong backend cho MỘT video sắp đăng (nên truyền đủ like, comment và video_id):
    feats = view_history_one(prev_ts, prev_views, prev_durations, t_target, target_duration,
                             prev_likes, prev_comments, prev_video_ids)

Số video hợp lệ (v_n_elig) KHÔNG phải đặc trưng (nó là vị trí trong cửa sổ crawl); nó nằm trong
data/processed/eval_meta.csv.

Tạo lại file:  uv run python -m module3.shared_data
"""
from pathlib import Path

import numpy as np
import pandas as pd

from module3.channel_history import SHORT_SEC

ROOT = Path(__file__).resolve().parents[2]          # đúng khi file nằm ở src/module3/
RAW_DIR = ROOT / "data" / "raw"
VIEW_HISTORY_PATH = ROOT / "data" / "processed" / "view_history.csv"

LAG_DAYS = 14          # độ trễ "chín" lượt xem
MIN_N = 5              # cần ít nhất 5 video hợp lệ, nếu không mọi cột v_ đều là NaN
MIN_INNER = 5          # hit_j chỉ xác định khi video j có >= 5 video đăng trước nó
VIEW_FLOOR = 10_000    # ngưỡng 10k trong định nghĩa nhãn
HIT_RATIO = 2.0        # ngưỡng "gấp đôi trung vị" trong định nghĩa nhãn
DAY = 86400

VIEW_HIST_COLS = [
    "v_share_10k",     # tỷ lệ video hợp lệ đạt >= 10.000 lượt xem
    "v_hit_rate",      # tỷ lệ video hợp lệ "bứt phá": view >= 2 x (trung vị view các video trước CHÍNH NÓ + 1)
    "v_trend10",       # trung vị log1p(view) của 10 video hợp lệ gần nhất - trung vị của mọi video hợp lệ
    "v_fmt_dev",       # trung vị log1p(view) của video hợp lệ CÙNG DẠNG (short/dài) với video này - trung vị chung
    "v_fmt_hit_rate",  # v_hit_rate chỉ tính trên video hợp lệ cùng dạng
    "v_eng_med",       # trung vị (like + comment) / view của các video hợp lệ (like/comment bị ẩn = 0, giống crawler)
]
# Tính sẵn nhưng KHÔNG nằm trong danh sách mặc định (thừa: bỏ đi không làm giảm AP, xem REPORT.md)
VIEW_HIST_OPTIONAL = ["v_logv_med_all", "v_logv_med10", "v_logv_med30"]
DIAG_COLS = ["v_n_elig"]            # KHÔNG phải đặc trưng
_ALL = VIEW_HIST_COLS + VIEW_HIST_OPTIONAL
_INPUT_COLS = ["video_id", "channel_id", "published_at", "view_count", "like_count", "comment_count", "duration_sec"]


def _epoch_seconds(published_at):
    ts = pd.to_datetime(pd.Series(published_at), format="ISO8601", utc=True)
    return ((ts - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).round().astype("int64").values


def _hit_flags(t, views):
    """hit_j = 1 nếu views_j >= 2 * (trung vị views các video đăng TRƯỚC j + 1); NaN nếu j có < MIN_INNER video trước."""
    em = pd.Series(views).expanding(min_periods=MIN_INNER).median().values      # em[k-1] = median(views[0:k])
    k_in = np.searchsorted(t, t, side="left")                                    # số video đăng trước j (không tính video trùng giờ)
    med_before = np.full(len(t), np.nan)
    ok = k_in >= 1
    med_before[ok] = em[k_in[ok] - 1]
    return np.where(np.isnan(med_before), np.nan, (views >= HIT_RATIO * (med_before + 1.0)).astype(float))


def _prefix_table(t, views, eng, short):
    """Hàng k-1 của mỗi mảng = thống kê trên k video đầu tiên (đã sắp theo thời gian) của kênh."""
    lv = pd.Series(np.log1p(views))
    hit = pd.Series(_hit_flags(t, views))
    med_all = lv.expanding(min_periods=MIN_N).median()
    med10 = lv.rolling(10, min_periods=MIN_N).median()
    tab = {
        "v_share_10k": pd.Series((views >= VIEW_FLOOR).astype(float)).expanding(min_periods=MIN_N).mean(),
        "v_hit_rate": hit.expanding(min_periods=MIN_N).mean(),
        "v_trend10": med10 - med_all,
        "v_eng_med": pd.Series(eng).expanding(min_periods=MIN_N).median(),
        "v_logv_med_all": med_all,
        "v_logv_med10": med10,
        "v_logv_med30": lv.rolling(30, min_periods=MIN_N).median(),
    }
    for name, mask in (("short", short), ("long", ~short)):      # bảng riêng cho từng dạng video
        tab[f"_fmt_dev_{name}"] = lv.where(mask).expanding(min_periods=MIN_N).median() - med_all
        tab[f"_fmt_hit_{name}"] = hit.where(mask).expanding(min_periods=MIN_N).mean()
    return {k: v.values for k, v in tab.items()}


def compute_view_history(df, lag_days=LAG_DAYS):
    """df = TOÀN BỘ video của các kênh (train + test gộp lại). Trả về [video_id] + v_* + v_n_elig."""
    views = pd.to_numeric(df["view_count"], errors="coerce").astype(float).values
    likes = pd.to_numeric(df["like_count"], errors="coerce").fillna(0).astype(float).values
    comments = pd.to_numeric(df["comment_count"], errors="coerce").fillna(0).astype(float).values
    d = pd.DataFrame({
        "video_id": df["video_id"].values,
        "ch": df["channel_id"].values,
        "t": _epoch_seconds(df["published_at"].values),
        "views": views,
        "eng": (likes + comments) / np.maximum(views, 1.0),
        "short": pd.to_numeric(df["duration_sec"], errors="coerce").values <= SHORT_SEC,
    }).sort_values(["ch", "t", "video_id"], kind="mergesort").reset_index(drop=True)
    out = {c: np.full(len(d), np.nan) for c in _ALL}
    n_elig = np.zeros(len(d), dtype=int)
    lag = int(round(lag_days * DAY))
    for idx in d.groupby("ch", sort=False).indices.values():
        t, short = d["t"].values[idx], d["short"].values[idx]
        table = _prefix_table(t, d["views"].values[idx], d["eng"].values[idx], short)
        # số video hợp lệ của từng video: đăng trước nó (nghiêm ngặt) VÀ trước ít nhất lag_days ngày
        k = np.minimum(np.searchsorted(t, t - lag, side="right"), np.searchsorted(t, t, side="left"))
        n_elig[idx] = k
        ok = k >= 1
        for c in _ALL:
            if c.startswith("v_fmt"):
                continue
            a = np.full(len(idx), np.nan)
            a[ok] = table[c][k[ok] - 1]
            out[c][idx] = a
        dev = np.full(len(idx), np.nan)
        fhit = np.full(len(idx), np.nan)
        for name, mask in (("short", short), ("long", ~short)):   # mỗi video lấy bảng của đúng dạng của nó
            sel = ok & mask
            dev[sel] = table[f"_fmt_dev_{name}"][k[sel] - 1]
            fhit[sel] = table[f"_fmt_hit_{name}"][k[sel] - 1]
        out["v_fmt_dev"][idx] = dev
        out["v_fmt_hit_rate"][idx] = fhit
    res = pd.DataFrame({"video_id": d["video_id"].values, **out})
    res["v_n_elig"] = n_elig
    return res


def view_history_one(prev_published_ts, prev_view_counts, prev_duration_sec, t_target, target_duration_sec,
                     prev_like_counts=None, prev_comment_counts=None, prev_video_ids=None, lag_days=LAG_DAYS):
    """Đặc trưng v_* cho MỘT video sắp đăng lúc t_target (epoch giây) — dùng trong backend.

    prev_*: các video khác của kênh lấy qua YouTube API (thứ tự bất kỳ). Hàm tự bỏ video đăng sau
    t_target và video đăng trong vòng lag_days ngày trước t_target.
    Phải loại TRƯỚC khi gọi (giống prepare_dataset_split.py): video không có viewCount,
    viewCount = 0 hoặc duration = 0 (livestream/premiere chưa phát).
    prev_video_ids: nên truyền để các video trùng giờ đăng được xếp theo video_id, đúng như bản batch."""
    t = np.asarray(prev_published_ts, dtype="int64")
    if prev_video_ids is not None:
        o = np.lexsort((np.asarray(prev_video_ids, dtype=str), t))      # theo (thời gian, video_id)
    else:
        o = np.argsort(t, kind="mergesort")
    t = t[o]
    v = np.asarray(prev_view_counts, dtype=float)[o]
    dur = np.asarray(prev_duration_sec, dtype=float)[o]
    keep = (t < t_target) & (t <= t_target - int(round(lag_days * DAY)))
    hit_all = _hit_flags(t, v)                       # hit dùng mọi video đăng trước j trong danh sách đã lấy
    t, v, dur, hit = t[keep], v[keep], dur[keep], hit_all[keep]
    f = {c: np.nan for c in _ALL}
    f["v_n_elig"] = int(len(v))
    if len(v) < MIN_N:
        return f
    lv = np.log1p(v)

    def mean_min(a):
        a = a[~np.isnan(a)]
        return float(a.mean()) if len(a) >= MIN_N else np.nan

    f["v_share_10k"] = float((v >= VIEW_FLOOR).mean())
    f["v_hit_rate"] = mean_min(hit)
    f["v_logv_med_all"] = float(np.median(lv))
    f["v_logv_med10"] = float(np.median(lv[-10:]))
    f["v_logv_med30"] = float(np.median(lv[-30:]))
    f["v_trend10"] = f["v_logv_med10"] - f["v_logv_med_all"]
    same = (dur <= SHORT_SEC) == (target_duration_sec <= SHORT_SEC)
    if same.sum() >= MIN_N:
        f["v_fmt_dev"] = float(np.median(lv[same])) - f["v_logv_med_all"]
    f["v_fmt_hit_rate"] = mean_min(hit[same])
    if prev_like_counts is not None and prev_comment_counts is not None:
        # likeCount / commentCount bị ẩn: truyền 0 (crawler cũng ghi 0) để giống dữ liệu huấn luyện
        lk = np.nan_to_num(np.asarray(prev_like_counts, dtype=float))[o][keep]
        cm = np.nan_to_num(np.asarray(prev_comment_counts, dtype=float))[o][keep]
        f["v_eng_med"] = float(np.median((lk + cm) / np.maximum(v, 1.0)))
    return f


def attach_view_history(df, path=VIEW_HISTORY_PATH):
    """Gắn VIEW_HIST_COLS vào df theo video_id (giữ nguyên thứ tự và index của df).

    NaN ở các cột v_ là hợp lệ (kênh chưa đủ MIN_N video hợp lệ) — KHÔNG điền giá trị thay thế.
    Video không có trong file thì báo lỗi. Gọi lại nhiều lần trên cùng df vẫn cho cùng kết quả."""
    hist = pd.read_csv(path, usecols=["video_id"] + VIEW_HIST_COLS)
    base = df.drop(columns=[c for c in VIEW_HIST_COLS if c in df.columns])
    merged = base.merge(hist, on="video_id", how="left", validate="one_to_one", indicator=True)
    merged.index = df.index
    missing = int((merged["_merge"] != "both").sum())
    if missing:
        raise ValueError(f"{missing} video không có trong {path}; hãy chạy lại "
                         "`uv run python -m module3.shared_data`.")
    return merged.drop(columns="_merge")
