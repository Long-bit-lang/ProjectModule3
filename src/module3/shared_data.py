"""Lớp dữ liệu dùng chung: nạp train/test, vai trò từng cột, file phụ theo video_id.

    from module3.shared_data import load_split, attach_side_features, load_eval_meta
    df = load_split("train")                    # 41 cột gốc, đã chuẩn hóa cách đọc
    df = attach_side_features(df, views=False)  # + HIST_COLS (và VIEW_HIST_COLS nếu views=True)
    meta = load_eval_meta(df)                   # cờ & nhãn phụ để ĐÁNH GIÁ, không bao giờ là đặc trưng
    assert_feature_columns(X.columns)           # chặn cột cấm lọt vào ma trận đặc trưng

Tạo lại toàn bộ file phụ + SHA256SUMS:   uv run python -m module3.shared_data
Kiểm tra file phụ còn khớp dữ liệu gốc:   uv run python -m module3.shared_data --check
"""
import hashlib
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from module3.channel_history import (HIST_BOOKKEEPING, HIST_COLS, HIST_EXTRA_COLS, HISTORY_PATH, RAW_DIR, ROOT,
                                     attach_channel_history, compute_channel_history)
from module3.view_history import VIEW_HIST_COLS, VIEW_HISTORY_PATH, attach_view_history, compute_view_history

PROCESSED_DIR = ROOT / "data" / "processed"
EVAL_META_PATH = PROCESSED_DIR / "eval_meta.csv"
FOLDS_PATH = PROCESSED_DIR / "channel_folds.csv"
SUMS_PATH = PROCESSED_DIR / "SHA256SUMS"
TARGET = "is_viral"

# ----------------------------------------------------------------------------- vai trò cột
# Kết quả sau khi đăng hoặc dấu vết lúc crawl: KHÔNG BAO GIỜ là đặc trưng.
FORBIDDEN_COLS = ["view_count", "like_count", "comment_count", "channel_median_views", "viral_ratio",
                  "viral_score_log", "engagement_rate", "crawled_at"]
# Định danh: channel_id chỉ dùng làm khóa nhóm fold / lịch sử.
ID_COLS = ["video_id", "channel_id", "channel_title", "channel_custom_url", "thumbnail_url"]
# Hằng số, gần hằng số hoặc trùng lặp với cột khác: bỏ.
DROP_COLS = ["dimension", "definition", "made_for_kids", "category_id", "duration_iso"]
# Chỉ được dùng qua giờ / thứ trong tuần (và channel_age_days); ngày tháng thô = tuổi video lúc crawl.
RAW_TIME_COLS = ["published_at", "channel_published_at"]
# Quy mô kênh chụp LÚC CRAWL, hằng số trong mỗi kênh (bộ ba = mã định danh kênh). Dùng được nếu backend
# gọi channels.list; giá trị của chúng là mức nền giữa các kênh, không phải xếp hạng video trong kênh.
SNAPSHOT_COLS = ["channel_subscribers", "channel_total_views", "channel_video_count"]
# Trạng thái nền tảng lúc crawl, có thể thay đổi sau khi đăng (phụ đề chỉ có bằng chứng gián tiếp).
CAUTION_COLS = ["caption", "licensed_content", "topic_categories", "default_audio_language"]
# Nội dung do người đăng nhập, là giá trị lúc crawl (có thể đã sửa sau khi đăng). Được phép dùng.
EDITABLE_TEXT_COLS = ["title", "description", "tags", "tag_count", "desc_full_char_len", "desc_full_word_count",
                      "desc_url_count", "desc_hashtag_count", "desc_has_timestamps"]
# Cột trong eval_meta.csv: nhãn phụ, cờ, vị trí, tuổi. Chỉ để cắt lát / đánh giá.
EVAL_META_COLS = ["split", "video_age_days", "is_young_row", "hist_n", "hist_span_days", "win_n", "is_newest20",
                  "v_n_elig", "fmt", "is_viral_fmt", "is_viral_prior20", "ch_floor_bound", "ch_never_10k",
                  "likes_hidden_suspect", "c3_only_negative", "title_dup_n"]
NEVER_FEATURES = FORBIDDEN_COLS + ID_COLS + RAW_TIME_COLS + EVAL_META_COLS + HIST_BOOKKEEPING + [TARGET]

_TEXT_COLS = ["title", "description", "tags", "topic_categories", "default_language", "default_audio_language",
              "channel_country", "channel_custom_url"]
_INVISIBLE = dict.fromkeys(list(range(0x200B, 0x2010)) + list(range(0x202A, 0x202F)) + list(range(0x2060, 0x206A))
                           + [0xFEFF, 0x00AD])


def norm_text(s):
    """Chuẩn hóa một chuỗi: Unicode NFC, bỏ ký tự vô hình (zero-width, bidi), gộp khoảng trắng."""
    if not isinstance(s, str):
        return ""
    return " ".join(unicodedata.normalize("NFC", s).translate(_INVISIBLE).split())


def load_split(split="train", raw_dir=RAW_DIR):
    """Đọc youtube_train.csv / youtube_test.csv với cùng một quy ước cho mọi track.

    * Chỉ ô rỗng mới là thiếu (chuỗi như "null", "NA" trong tiêu đề/tags được giữ nguyên).
    * Các cột văn bản thiếu -> chuỗi rỗng.
    * Không đổi số dòng, thứ tự dòng hay nhãn.
    """
    if split not in ("train", "test"):
        raise ValueError("split phải là 'train' hoặc 'test'")
    df = pd.read_csv(Path(raw_dir) / f"youtube_{split}.csv", keep_default_na=False, na_values=[""])
    for c in _TEXT_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str)
    return df


def tags_missing(df):
    """Định nghĩa duy nhất của 'không gắn tag': tag_count == 0 (không đếm bằng cách tách chuỗi tags)."""
    return (pd.to_numeric(df["tag_count"], errors="coerce").fillna(0) == 0).astype(int)


def attach_side_features(df, views=False, extra=False):
    """Gắn HIST_COLS (và HIST_EXTRA_COLS nếu extra=True, VIEW_HIST_COLS nếu views=True) theo video_id."""
    out = attach_channel_history(df, HIST_COLS + (HIST_EXTRA_COLS if extra else []))
    return attach_view_history(out) if views else out


def load_eval_meta(df, path=EVAL_META_PATH):
    """Trả về DataFrame EVAL_META_COLS xếp đúng theo các dòng của df (cùng index)."""
    meta = pd.read_csv(path).set_index("video_id")
    missing = ~df["video_id"].isin(meta.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} video không có trong {path}")
    out = meta.loc[df["video_id"].to_numpy(), EVAL_META_COLS]
    out.index = df.index
    return out


def assert_feature_columns(columns):
    """Báo lỗi nếu ma trận đặc trưng chứa cột cấm, cột định danh, ngày tháng thô hoặc cột của eval_meta."""
    bad = sorted(set(map(str, columns)) & set(NEVER_FEATURES))
    if bad:
        raise ValueError(f"Cột không được phép làm đặc trưng: {bad}")


# ----------------------------------------------------------------------------- tạo file phụ
def build_eval_meta(full):
    """full = train + test gộp lại, có cột `split`. Trả về [video_id] + EVAL_META_COLS theo thứ tự dòng của full."""
    al = full.copy()
    pub = pd.to_datetime(al["published_at"], format="ISO8601", utc=True)
    crawl = pd.to_datetime(al["crawled_at"], format="ISO8601", utc=True)
    is_train = al["split"] == "train"
    views = al["view_count"].astype(float)
    likes = al["like_count"].fillna(0).clip(lower=0).astype(float)
    comments = al["comment_count"].fillna(0).clip(lower=0).astype(float)
    eng = (likes + comments) / views.clip(lower=1)
    floor = float(eng[is_train].quantile(0.05))
    passes_c3 = eng >= floor

    al["video_age_days"] = (crawl - pub).dt.total_seconds() / 86400
    med_age = al[is_train].groupby("channel_id")["video_age_days"].median()
    # Dòng "trẻ": video < 30 ngày trong kênh mà tập tham chiếu (video train) đã già. Nhóm này có tỷ lệ viral
    # thấp hơn, nhưng một lần crawl không tách được nguyên nhân (lượt xem chưa chín hay vị trí trong cửa sổ).
    al["is_young_row"] = ((al["video_age_days"] < 30) & (al["channel_id"].map(med_age) >= 30)).astype(int)

    hist = compute_channel_history(al)
    al["hist_n"] = hist["hist_n"].to_numpy()
    al["hist_span_days"] = hist["hist_span_days"].to_numpy()
    al["win_n"] = al.groupby("channel_id")["video_id"].transform("count")
    order = al.assign(_pub=pub).sort_values(["channel_id", "_pub", "video_id"]).index
    rank_from_newest = al.loc[order].groupby("channel_id").cumcount(ascending=False)
    al["is_newest20"] = (rank_from_newest.reindex(al.index) < 20).astype(int)   # lát "giống lúc serve"
    vh = compute_view_history(al).set_index("video_id")
    al["v_n_elig"] = vh.loc[al["video_id"].to_numpy(), "v_n_elig"].to_numpy()

    dur = al["duration_sec"].astype(float)
    al["fmt"] = np.select([dur <= 60, dur <= 180, dur <= 3600], ["S", "M", "L"], default="V")
    # Nhãn phụ 1: trung vị kênh tính riêng cho video ngắn (<= 180 giây) và dài; ô có < 10 video train thì
    # dùng trung vị cả kênh. Ba tiêu chí giống is_viral.
    short_form = dur <= 180
    cell = al[is_train].assign(sf=short_form[is_train]).groupby(["channel_id", "sf"])["view_count"].agg(["median", "size"])
    key = pd.MultiIndex.from_arrays([al["channel_id"], short_form])
    cell_med = pd.Series(cell["median"].reindex(key).to_numpy(), index=al.index)
    cell_n = pd.Series(cell["size"].reindex(key).to_numpy(), index=al.index).fillna(0)
    ch_med = al["channel_id"].map(al[is_train].groupby("channel_id")["view_count"].median())
    ref_fmt = cell_med.where(cell_n >= 10, ch_med)
    al["is_viral_fmt"] = ((views / (ref_fmt + 1.0) >= 2.0) & (views >= 10_000) & passes_c3).astype(int)
    # Nhãn phụ 2: mẫu số = trung vị lượt xem của tối đa 20 video ngay trước (cần >= 10), thay cho trung vị cả kênh.
    srt = al.assign(_pub=pub, _v=views).sort_values(["channel_id", "_pub", "video_id"])
    ref20 = srt.groupby("channel_id")["_v"].transform(lambda x: x.shift().rolling(20, min_periods=10).median())
    lab20 = ((srt["_v"] / (ref20 + 1.0) >= 2.0) & (srt["_v"] >= 10_000) & passes_c3.reindex(srt.index)).astype(float)
    lab20[ref20.isna()] = np.nan
    al["is_viral_prior20"] = lab20.reindex(al.index)

    tr_views = al[is_train].groupby("channel_id")["view_count"]
    al["ch_floor_bound"] = (2 * (al["channel_id"].map(tr_views.median()) + 1.0) < 10_000).astype(int)
    al["ch_never_10k"] = (al["channel_id"].map(tr_views.max()) < 10_000).astype(int)
    al["likes_hidden_suspect"] = ((likes == 0) & (views >= 10_000)).astype(int)
    al["c3_only_negative"] = ((al["viral_ratio"] >= 2.0) & (views >= 10_000) & ~passes_c3).astype(int)
    title_key = al["title"].map(norm_text).str.casefold()
    al["title_dup_n"] = title_key.groupby([al["channel_id"], title_key]).transform("size")
    return al[["video_id"] + EVAL_META_COLS].reset_index(drop=True)


def build_all():
    """Tính mọi file phụ trong bộ nhớ: {tên file: DataFrame}. Thứ tự dòng = train rồi test, như file gốc."""
    full = pd.concat([load_split("train").assign(split="train"), load_split("test").assign(split="test")],
                     ignore_index=True)
    hist = compute_channel_history(full)
    views = compute_view_history(full).set_index("video_id").loc[full["video_id"].to_numpy()].reset_index()
    return {
        HISTORY_PATH.name: hist[["video_id"] + HIST_COLS + HIST_EXTRA_COLS],
        VIEW_HISTORY_PATH.name: views[["video_id"] + VIEW_HIST_COLS],
        EVAL_META_PATH.name: build_eval_meta(full),
    }


def _csv_bytes(df):
    return df.to_csv(index=False, float_format="%.6g", lineterminator="\n").encode("utf-8")


def _sha256(b):
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    check = "--check" in (sys.argv[1:] if argv is None else argv)
    built = {name: _csv_bytes(df) for name, df in build_all().items()}
    sums = {name: _sha256(b) for name, b in built.items()}
    for p in (FOLDS_PATH, RAW_DIR / "youtube_train.csv", RAW_DIR / "youtube_test.csv"):
        sums[p.name] = _sha256(p.read_bytes())
    if check:
        recorded = dict(line.split()[::-1] for line in SUMS_PATH.read_text().splitlines() if line.strip())
        bad = [n for n in sums if recorded.get(n) != sums[n]]
        on_disk = [n for n in built if _sha256((PROCESSED_DIR / n).read_bytes()) != sums[n]]
        if bad or on_disk:
            print(f"KHÔNG KHỚP — SHA256SUMS: {bad}; file trên đĩa: {on_disk}")
            return 1
        print(f"OK: {len(sums)} file khớp SHA256SUMS và file phụ tái lập đúng từ dữ liệu gốc.")
        return 0
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, b in built.items():
        (PROCESSED_DIR / name).write_bytes(b)
        print(f"Đã lưu data/processed/{name} ({len(b) / 1e6:.2f} MB)")
    SUMS_PATH.write_text("".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
    print("Đã lưu data/processed/SHA256SUMS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
