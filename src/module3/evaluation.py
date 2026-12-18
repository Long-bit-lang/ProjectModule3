"""Quy trình đánh giá dùng chung cho cả hai track (XGBoost, LightGBM).

Mọi thứ độc lập với mô hình. Mỗi track chỉ cần cung cấp
    fit_predict(X_train, y_train, X_valid, seed) -> mảng 1 chiều điểm số của các dòng validation
(ví dụ: dựng Pipeline của track, fit rồi trả về predict_proba[:, 1]).

    folds = load_fold_map()                                   # 223 kênh -> fold, fold_r2, fold_r3
    res   = cv_score(X, y, channel_id, fit_predict, folds)     # bước 1: mục tiêu Optuna = res["ap_fold_mean"]
    res3  = cv_score_repeated(X, y, channel_id, fit_predict, folds)   # bước 2: 5 fold x 3 cách chia
    thr   = f1_threshold(y, res["oof"]);  crossfit_threshold_report(y, res["oof"], res["fold"])
    cal   = fit_platt(y, res["oof"]);     crossfit_calibration_report(y, res["oof"], res["fold"])
    ci    = channel_bootstrap_ci(y, res["oof"], channel_id)

Quy tắc bắt buộc
* Fold lấy từ data/processed/channel_folds.csv theo channel_id, KHÔNG dùng StratifiedGroupKFold có seed
  trong notebook: bộ chia có seed xáo lại fold khi chỉ bỏ một dòng (trung vị 27-38/223 kênh đổi fold).
* KHÔNG early stopping trên fold validation (làm PR-AUC CV đẹp hơn thật khoảng 0,008). Coi n_estimators
  là một chiều tìm kiếm, hoặc dừng sớm trên một phần tách ra từ TRAIN của fold.
* Chênh lệch PR-AUC nhỏ hơn TIE_1X5 (một cách chia) hay TIE_3X5 (ba cách chia) là hòa.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve, f1_score,
                             precision_score, recall_score, log_loss, brier_score_loss)

FOLDS_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "channel_folds.csv"
FOLD_COLS = ("fold", "fold_r2", "fold_r3")
# Chênh lệch PR-AUC trung bình fold nhỏ nhất KHÔNG giải thích được bằng việc đổi seed của cùng một cấu hình
# (p95 đo trên LightGBM cố định). Với PR-AUC gộp (pooled) dùng khoảng 0,009 thay cho TIE_1X5.
TIE_1X5 = 0.007      # một cách chia 5 fold cố định, một seed mô hình
TIE_3X5 = 0.004      # 5 fold x 3 cách chia (fold, fold_r2, fold_r3)
# Ngưỡng thận trọng hơn (chưa đo trên cặp cấu hình), dùng khi pipeline nhiễu hơn
TIE_1X5_NOISY = 0.010
TIE_3X5_NOISY = 0.006


# --------------------------------------------------------------------------- folds
def load_fold_map(path=FOLDS_PATH):
    fm = pd.read_csv(path)
    assert fm["channel_id"].is_unique, "duplicate channel_id in the fold map"
    return fm.set_index("channel_id")


def row_folds(channel_id, fold_map, col="fold"):
    """row -> fold id.  Depends ONLY on channel_id, so it is invariant to row order, row filters and label changes."""
    f = pd.Series(np.asarray(channel_id)).map(fold_map[col])
    if f.isna().any():
        missing = pd.Series(np.asarray(channel_id))[f.isna()].unique()[:5]
        raise ValueError(f"{int(f.isna().sum())} rows belong to channels that are not in the fold map, e.g. {list(missing)}")
    return f.to_numpy().astype(int)


def group_splits(channel_id, fold_map, col="fold"):
    """Danh sách (train_idx, valid_idx) theo bản đồ fold cố định; dùng được ở mọi nơi nhận `cv=`."""
    f = row_folds(channel_id, fold_map, col)
    idx = np.arange(len(f))
    return [(idx[f != k], idx[f == k]) for k in sorted(np.unique(f))]


# --------------------------------------------------------------------------- metrics
def within_channel_auc(y, p, channel_id, min_pos=3, min_neg=3):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(channel_id)})
    a = [roc_auc_score(t.y, t.p) for _, t in d.groupby("g") if t.y.sum() >= min_pos and (1 - t.y).sum() >= min_neg]
    return float(np.mean(a)), len(a)


def channel_bootstrap_ci(y, p, channel_id, metric=average_precision_score, B=1000, seed=0, alpha=0.05):
    """percentile CI from resampling whole channels (uncertainty about NEW channels)."""
    y = np.asarray(y); p = np.asarray(p)
    codes, uniq = pd.factorize(np.asarray(channel_id))
    rows = [np.where(codes == i)[0] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(B):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(uniq), len(uniq))])
        stats.append(metric(y[idx], p[idx]))
    stats = np.array(stats)
    return dict(point=float(metric(y, p)), se=float(stats.std(ddof=1)),
                lo=float(np.quantile(stats, alpha / 2)), hi=float(np.quantile(stats, 1 - alpha / 2)))


# --------------------------------------------------------------------------- cross-validation
def cv_score(X, y, channel_id, fit_predict, fold_map, col="fold", seed=42):
    """One channel-grouped 5-fold CV on a fixed map.  NO early stopping on the validation fold inside fit_predict.
    Optuna objective = result["ap_fold_mean"]; log the other entries as trial.user_attrs."""
    y = np.asarray(y).astype(int)
    f = row_folds(channel_id, fold_map, col)
    oof = np.zeros(len(y))
    is_df = hasattr(X, "iloc")
    for k in sorted(np.unique(f)):
        tr, va = np.where(f != k)[0], np.where(f == k)[0]
        Xtr, Xva = (X.iloc[tr], X.iloc[va]) if is_df else (X[tr], X[va])
        oof[va] = fit_predict(Xtr, y[tr], Xva, seed)
    fold_ap = [float(average_precision_score(y[f == k], oof[f == k])) for k in sorted(np.unique(f))]
    pc = np.clip(oof, 1e-6, 1 - 1e-6)
    return dict(ap_fold_mean=float(np.mean(fold_ap)), ap_fold_sd=float(np.std(fold_ap, ddof=1)), fold_ap=fold_ap,
                ap_pooled=float(average_precision_score(y, oof)), auc=float(roc_auc_score(y, oof)),
                wc_auc=within_channel_auc(y, oof, channel_id)[0], logloss=float(log_loss(y, pc)),
                oof=oof, fold=f)


def cv_score_repeated(X, y, channel_id, fit_predict, fold_map, cols=FOLD_COLS, seeds=(42,)):
    """Stage 2: 5-fold x 3 repeats (x optional seeds).  Returns the averaged metrics + every single run."""
    runs = [cv_score(X, y, channel_id, fit_predict, fold_map, c, s) for c in cols for s in seeds]
    keys = ["ap_fold_mean", "ap_pooled", "auc", "wc_auc", "logloss"]
    out = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    out["runs"] = runs
    return out


def is_tie(score_a, score_b, repeated=True, noisy=False):
    """True when two mean-of-fold PR-AUC values cannot be told apart.  noisy=True: XGBoost pipeline thresholds."""
    if noisy:
        return abs(score_a - score_b) < (TIE_3X5_NOISY if repeated else TIE_1X5_NOISY)
    return abs(score_a - score_b) < (TIE_3X5 if repeated else TIE_1X5)


# --------------------------------------------------------------------------- threshold
def f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    j = int(np.argmax(f1))
    return float(th[j])


def crossfit_threshold_report(y, oof, fold):
    """Honest F1 of 'threshold chosen on OOF': for fold k the threshold comes from the OOF scores of the OTHER folds."""
    y = np.asarray(y).astype(int); rows = []
    for k in sorted(np.unique(fold)):
        o, v = fold != k, fold == k
        t = f1_threshold(y[o], oof[o]); pred = (oof[v] >= t).astype(int)
        rows.append(dict(fold=int(k), threshold=t, f1=f1_score(y[v], pred), precision=precision_score(y[v], pred, zero_division=0),
                         recall=recall_score(y[v], pred), flagged=float(pred.mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- calibration (Platt on the logit of the OOF score)
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(y, oof):
    """Final calibrator: fitted on the pooled channel-grouped OOF scores of the selected configuration."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof), np.asarray(y).astype(int))


def apply_platt(cal, p):
    return cal.predict_proba(_logit(p))[:, 1]


def crossfit_calibration_report(y, oof, fold):
    """Honest log-loss / Brier of the calibrator: fitted on the OOF of the other folds, applied to fold k."""
    y = np.asarray(y).astype(int); cal = np.zeros(len(y))
    for k in sorted(np.unique(fold)):
        o, v = fold != k, fold == k
        cal[v] = apply_platt(fit_platt(y[o], oof[o]), oof[v])
    raw = np.clip(oof, 1e-6, 1 - 1e-6)
    return dict(logloss_raw=float(log_loss(y, raw)), logloss_platt=float(log_loss(y, cal)),
                brier_raw=float(brier_score_loss(y, raw)), brier_platt=float(brier_score_loss(y, cal)),
                mean_p_raw=float(raw.mean()), mean_p_platt=float(cal.mean()), base_rate=float(y.mean()), calibrated=cal)


# --------------------------------------------------------------------------- lịch sử trống (kênh mới)
def blank_history(X, cols, frac=0.15, key=None, seed=0):
    """"History dropout": trả về bản sao của X trong đó một tỷ lệ `frac` dòng bị xóa trắng (NaN) TOÀN BỘ
    các cột lịch sử `cols` (h_* và v_* cùng một mặt nạ). CHỈ áp dụng cho phần TRAIN của mỗi fold.

    Lý do: kênh mới hoặc lỗi API lúc serve -> mọi cột lịch sử là NaN, mà dữ liệu huấn luyện gần như không
    có dòng nào như vậy (171 dòng). Không có bước này mô hình xử lý trường hợp đó kém hơn cả mô hình
    không dùng lịch sử. key (ví dụ video_id) làm mặt nạ không phụ thuộc thứ tự dòng."""
    cols = [c for c in cols if c in X.columns]
    if key is None:
        u = np.random.default_rng(seed).random(len(X))
    else:
        h = pd.util.hash_pandas_object(pd.Series(np.asarray(key)).astype(str) + f"|{seed}", index=False)
        u = (h.to_numpy() % 1_000_003) / 1_000_003
    out = X.copy()
    vals = out[cols].to_numpy(dtype=float, copy=True)
    vals[u < frac] = np.nan
    out[cols] = vals
    return out


def slice_report(y, p, channel_id, masks):
    """PR-AUC / ROC-AUC / AUC trong kênh / điểm trung bình trên từng lát {tên: mặt nạ bool}."""
    y = np.asarray(y).astype(int); p = np.asarray(p); g = np.asarray(channel_id); rows = []
    for name, m in {"all": np.ones(len(y), bool), **masks}.items():
        m = np.asarray(m, dtype=bool)
        if y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        rows.append(dict(slice=name, n=int(m.sum()), base_rate=float(y[m].mean()),
                         pr_auc=float(average_precision_score(y[m], p[m])), roc_auc=float(roc_auc_score(y[m], p[m])),
                         wc_auc=within_channel_auc(y[m], p[m], g[m])[0], mean_score=float(p[m].mean())))
    return pd.DataFrame(rows)
