"""Đặc trưng lịch sử kênh từ METADATA (h_*) — dùng chung cho mọi track.

Mỗi đặc trưng của một video chỉ được tính từ các video CÙNG KÊNH đăng TRƯỚC nó (nghiêm ngặt).
Chỉ đọc: video_id, channel_id, published_at, duration_sec, title, tag_count. Không đọc lượt xem,
lượt thích, bình luận, nhãn hay crawled_at.

Quy ước
-------
* Các video trùng đúng một thời điểm đăng là một "lần đăng": chúng dùng chung lịch sử và không
  nhìn thấy nhau. Vì vậy kết quả không phụ thuộc thứ tự dòng hay video_id, và đặc trưng của một
  video không đổi khi xóa mọi video đăng cùng lúc hoặc sau nó (tests/test_shared_data.py).
* Video không có video nào đăng trước trong dữ liệu -> NaN ở mọi cột (để mô hình cây tự xử lý;
  KHÔNG điền 0 vì 0 là giá trị thật của h_logdur_dev). NaN nghĩa là "video cũ nhất trong cửa sổ
  crawl", không phải "video đầu tiên của kênh".
* Giờ địa phương = Asia/Ho_Chi_Minh (UTC+7).
* Lúc serve: ghép video sắp đăng vào cuối danh sách video đã đăng của kênh (lấy tối đa 200 video,
  bỏ video có view_count = 0 hoặc duration_sec = 0 như lúc tạo dữ liệu) rồi gọi cùng hàm này.

Nhóm cột (PR-AUC chia fold theo kênh, LightGBM cố định, nền 29 cột bảng = 0,31)
-------
HIST_COLS        h_logdur_med   trung vị log1p(duration_sec) của các video trước
                 h_logdur_dev   log1p(duration_sec) của video này - h_logdur_med      (+0,04 PR-AUC)
                 h_gap_days     số ngày từ lần đăng trước
                 h_gap_med      trung vị khoảng cách giữa các lần đăng trước
                 h_gap_ratio    h_gap_days / (h_gap_med + 0,01)                       (+0,006 PR-AUC)
HIST_EXTRA_COLS  h_tag_count_med/dev, h_title_len_med/dev, h_short_share, h_same_hour_share
                 -> đo được trong mức nhiễu (+0,001 ± 0,004); chỉ để thử nghiệm, không mặc định.

Số video đăng trước (hist_n) KHÔNG phải đặc trưng: trong dữ liệu nó chính là vị trí của video trong
cửa sổ 200 video đã crawl, tức thứ hạng tuổi video; lúc serve nó chỉ phụ thuộc số video lấy về.
Nó nằm trong data/processed/eval_meta.csv để cắt lát khi đánh giá.

Tạo lại file:  uv run python -m module3.shared_data
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
HISTORY_PATH = ROOT / "data" / "processed" / "channel_history.csv"

HIST_COLS = ["h_logdur_med", "h_logdur_dev", "h_gap_days", "h_gap_med", "h_gap_ratio"]
HIST_EXTRA_COLS = ["h_tag_count_med", "h_tag_count_dev", "h_title_len_med", "h_title_len_dev",
                   "h_short_share", "h_same_hour_share"]
HIST_BOOKKEEPING = ["hist_n", "hist_span_days"]      # không bao giờ là đặc trưng
SHORT_SEC = 60                                        # video <= 60 giây coi là short

_DAY = 86400
_VN_OFFSET = 7 * 3600
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def compute_channel_history(df):
    """df = TOÀN BỘ video của các kênh (train + test gộp lại).

    Trả về DataFrame [video_id] + HIST_COLS + HIST_EXTRA_COLS + HIST_BOOKKEEPING theo thứ tự dòng của df.
    """
    pub = pd.to_datetime(df["published_at"], format="ISO8601", utc=True)
    d = pd.DataFrame({
        "video_id": df["video_id"].to_numpy(),
        "ch": df["channel_id"].to_numpy(),
        "sec": ((pub - _EPOCH) // pd.Timedelta(seconds=1)).to_numpy(dtype="int64"),
        "dur": pd.to_numeric(df["duration_sec"], errors="coerce").clip(lower=0).to_numpy(dtype=float),
        "title_len": df["title"].fillna("").astype(str).str.len().to_numpy(dtype=float),
        "tag_count": pd.to_numeric(df["tag_count"], errors="coerce").to_numpy(dtype=float),
    })
    if d["video_id"].duplicated().any():
        raise ValueError("video_id phải là duy nhất")
    d = d.sort_values(["ch", "sec", "video_id"], kind="mergesort").reset_index(drop=True)
    d["logdur"] = np.log1p(d["dur"])
    d["is_short"] = (d["dur"] <= SHORT_SEC).astype(float)
    d["hour"] = ((d["sec"] + _VN_OFFSET) % _DAY) // 3600
    by_channel = d.groupby("ch", sort=False)
    event = [d["ch"], d["sec"]]

    def first_of_event(s):
        # Theo thứ tự đã sắp, các dòng đứng trước video ĐẦU TIÊN của một lần đăng chính là các video
        # đăng trước nghiêm ngặt; các video trùng giờ dùng chung lịch sử đó.
        return s.groupby(event, sort=False).transform("first")

    def over_earlier(col, stat):
        s = by_channel[col].transform(lambda x: getattr(x.shift().expanding(), stat)())
        return first_of_event(s)

    out = pd.DataFrame({"video_id": d["video_id"]})
    out["hist_n"] = first_of_event(by_channel.cumcount())
    out["hist_span_days"] = (d["sec"] - by_channel["sec"].transform("first")) / _DAY

    ev = d[["ch", "sec"]].drop_duplicates().reset_index(drop=True)          # một dòng cho mỗi lần đăng
    ev["gap"] = ev.groupby("ch", sort=False)["sec"].diff() / _DAY
    ev["gap_med"] = ev.groupby("ch", sort=False)["gap"].transform(lambda x: x.shift().expanding().median())
    m = d[["ch", "sec"]].merge(ev, on=["ch", "sec"], how="left", validate="many_to_one")
    out["h_gap_days"] = m["gap"].to_numpy()
    out["h_gap_med"] = m["gap_med"].to_numpy()
    out["h_gap_ratio"] = out["h_gap_days"] / (out["h_gap_med"] + 0.01)

    for c in ("logdur", "title_len", "tag_count"):
        med = over_earlier(c, "median")
        out[f"h_{c}_med"] = med
        out[f"h_{c}_dev"] = d[c] - med
    out["h_short_share"] = over_earlier("is_short", "mean")
    same_hour_earlier = first_of_event(d.groupby(["ch", "hour"], sort=False).cumcount())
    out["h_same_hour_share"] = same_hour_earlier / out["hist_n"].replace(0, np.nan)

    out = out[["video_id"] + HIST_COLS + HIST_EXTRA_COLS + HIST_BOOKKEEPING]
    return out.set_index("video_id").loc[df["video_id"].to_numpy()].reset_index()


def attach_channel_history(df, cols=None, path=HISTORY_PATH):
    """Gắn các cột h_* vào df theo video_id (giữ nguyên thứ tự và index của df).

    cols: mặc định HIST_COLS; truyền HIST_COLS + HIST_EXTRA_COLS nếu muốn thử nhóm mở rộng.
    NaN là hợp lệ — không điền giá trị thay thế. Gọi lại nhiều lần vẫn cho cùng kết quả.
    """
    cols = list(HIST_COLS if cols is None else cols)
    hist = pd.read_csv(path, usecols=["video_id"] + cols)
    base = df.drop(columns=[c for c in cols if c in df.columns])
    merged = base.merge(hist, on="video_id", how="left", validate="one_to_one", indicator=True)
    merged.index = df.index
    missing = int((merged["_merge"] != "both").sum())
    if missing:
        raise ValueError(f"{missing} video không có trong {path}; hãy chạy lại "
                         "`uv run python -m module3.shared_data`.")
    return merged.drop(columns="_merge")
