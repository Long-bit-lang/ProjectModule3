# Hướng dẫn tuning XGBoost và LightGBM trên lớp dữ liệu dùng chung

Tài liệu này dành cho hai bạn phụ trách Track 1 (XGBoost) và Track 2 (LightGBM). Nó nói rõ dữ liệu đã thay đổi gì, phải đánh giá mô hình như thế nào, và các bước tuning theo thứ tự. Mọi đoạn code dưới đây đã được chạy thử trên repo.

## 1. Vì sao phải làm lại

Hai mô hình hiện tại được chọn bằng `StratifiedKFold` ngẫu nhiên, nên cùng một kênh nằm ở cả phần train và phần validation. Mô hình học thuộc từng kênh thay vì học video nào sẽ viral.

| Cách đánh giá | PR-AUC | Ý nghĩa |
|---|---|---|
| Tập test hiện tại (kênh đã biết) | khoảng 0,53–0,59 | Kênh có sẵn trong train |
| Chia fold theo kênh (kênh mới) | 0,26 (XGBoost), 0,30 (LightGBM) | Kênh mô hình chưa từng thấy |

Người dùng web app gần như chắc chắn không thuộc 223 kênh trong dữ liệu, nên **con số "kênh mới" mới là con số thật**. Mục tiêu tuning là nâng con số đó.

Một thay đổi của dữ liệu cần biết: bản `channel_history.csv` đầu tiên có cột `h_n_prev`. Cột này đã bị loại vì nó chính là vị trí của video trong 200 video đã crawl, tức tuổi của video, và khi chạy thật nó chỉ phụ thuộc số video web app lấy về.

## 2. Những gì đã có sẵn

| Thành phần | Nội dung |
|---|---|
| `src/module3/shared_data.py` | Nạp dữ liệu, danh sách vai trò cột, gắn cột phụ, chặn cột cấm |
| `src/module3/evaluation.py` | Chia fold cố định, chấm điểm CV, ngưỡng F1, hiệu chuẩn, báo cáo theo lát |
| `data/processed/channel_folds.csv` | 223 kênh → 3 cách chia 5 fold (`fold`, `fold_r2`, `fold_r3`) |
| `data/processed/channel_history.csv` | Đặc trưng lịch sử kênh từ metadata (`h_*`) |
| `data/processed/view_history.csv` | Đặc trưng từ lượt xem các video trước (`v_*`), tùy chọn |
| `data/processed/eval_meta.csv` | Cờ và nhãn phụ để đánh giá, **không bao giờ là đặc trưng** |

`youtube_train.csv` và `youtube_test.csv` không đổi: cùng số dòng, cùng nhãn.

### Nhóm cột được phép dùng

| Nhóm | Cột | Khuyến nghị |
|---|---|---|
| `HIST_COLS` | `h_logdur_med`, `h_logdur_dev`, `h_gap_days`, `h_gap_med`, `h_gap_ratio` | **Dùng.** Tăng PR-AUC kênh mới từ 0,31 lên khoảng 0,35 |
| `VIEW_HIST_COLS` | `v_share_10k`, `v_hit_rate`, `v_trend10`, `v_fmt_dev`, `v_fmt_hit_rate`, `v_eng_med` | Tùy chọn, thêm khoảng +0,03 đến +0,04. Xem lưu ý bên dưới |
| `SNAPSHOT_COLS` | `channel_subscribers`, `channel_total_views`, `channel_video_count` | Dùng được (khoảng +0,03), nhưng đây là quy mô kênh lúc crawl, không giúp xếp hạng video trong cùng kênh |
| `HIST_EXTRA_COLS` | 6 cột `h_*` còn lại | Không cần: đo được trong mức nhiễu |
| `CAUTION_COLS` | `caption`, `licensed_content`, `topic_categories`, `default_audio_language` | Dùng thì ghi chú trong báo cáo: đây là trạng thái lúc crawl, có thể đổi sau khi đăng |

Lưu ý về `VIEW_HIST_COLS`: chúng chỉ dùng các video đã đăng trước ít nhất 14 ngày, để lượt xem lúc train và lúc chạy thật gần nhau. Độ lệch còn lại chưa đo được từ một lần crawl. Nhóm này chỉ dùng được nếu backend gọi được YouTube Data API. Hãy báo cáo kết quả **có và không có** nhóm này.

Đã thử và không có tác dụng, không cần tốn thời gian: cửa sổ trượt 5/10/20 video, số video đăng trong 1/7/90 ngày, tỷ lệ Shorts, độ giống tiêu đề với video trước, độ lệch giờ đăng, TF-IDF của description và tags (chủ yếu nhận diện lại kênh).

### Quy tắc về giá trị thiếu

- Cột `h_*` và `v_*` có NaN hợp lệ (video cũ nhất trong dữ liệu, kênh chưa đủ video). **Không điền 0 hay -1**: 0 là giá trị thật của `h_logdur_dev` và `v_trend10`.
- XGBoost và LightGBM tự xử lý NaN: bỏ `SimpleImputer`, đưa thẳng cột số vào.
- "Không gắn tag" chỉ có một định nghĩa: `tag_count == 0` (hàm `tags_missing`).

## 3. Nạp dữ liệu

```python
from module3.shared_data import load_split, attach_side_features, load_eval_meta, assert_feature_columns, TARGET
from module3.channel_history import HIST_COLS
from module3.view_history import VIEW_HIST_COLS
from module3.evaluation import (load_fold_map, cv_score, cv_score_repeated, blank_history, slice_report,
                                f1_threshold, crossfit_threshold_report, fit_platt, apply_platt,
                                crossfit_calibration_report, channel_bootstrap_ci, TIE_1X5, TIE_3X5)

SIDE = HIST_COLS                                   # hoặc HIST_COLS + VIEW_HIST_COLS
train = attach_side_features(load_split("train"), views=True)
meta = load_eval_meta(train)                       # chỉ để đánh giá
y = train[TARGET].astype(int).to_numpy()
groups = train["channel_id"].to_numpy()
folds = load_fold_map()
```

Dùng `load_split` thay cho `pd.read_csv` để cả hai track đọc dữ liệu cùng một cách.

## 4. Đưa cột phụ vào mô hình

Hai module `xgboost_features.py` và `lgbm_features.py` hiện chỉ trả về các cột của riêng chúng, nên cột gắn thêm **bị bỏ đi mà không báo lỗi**. Phải nối cột phụ vào sau bước dựng đặc trưng.

Mỗi track viết một hàm `fit_predict(X_train, y_train, X_valid, seed)` trả về điểm số của các dòng validation. Mọi phần còn lại của quy trình dùng chung hàm này.

### Track 1 — XGBoost

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, FunctionTransformer
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from module3.xgboost_features import make_features, NUM_COLS, CAT_COLS, TE_COLS

def xgb_features(df):
    z = make_features(df)
    z[SIDE] = df[SIDE].to_numpy()
    assert_feature_columns(z.columns)              # chặn cột cấm
    return z

def build_xgb(params, seed):
    pre = ColumnTransformer([
        ("num", "passthrough", NUM_COLS + SIDE),   # không impute
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("te", TargetEncoder(target_type="binary", smooth="auto",
                             cv=StratifiedKFold(5, shuffle=True, random_state=42)), TE_COLS),
    ], remainder="drop", sparse_threshold=0)
    model = XGBClassifier(objective="binary:logistic", tree_method="hist",
                          random_state=seed, n_jobs=2, **params)
    return Pipeline([("features", FunctionTransformer(xgb_features, validate=False)),
                     ("pre", pre), ("model", model)])

def xgb_fit_predict(params):
    def fit_predict(Xtr, ytr, Xva, seed):
        Xtr = blank_history(Xtr, SIDE, frac=0.15, key=Xtr["video_id"], seed=seed)
        return build_xgb(params, seed).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    return fit_predict
```

Nên bổ sung vào `NUM_COLS` của track các cột `desc_full_*` (thay cho `desc_visible_len`, `desc_word_count` vốn bị cắt ở 500 ký tự) và thử thêm `SNAPSHOT_COLS`.

### Track 2 — LightGBM

Bỏ phần TF-IDF: nó không cải thiện kết quả trên kênh mới. Chỉ lấy 29 cột bảng rồi nối cột phụ.

```python
import numpy as np
import lightgbm as lgb
from module3.lgbm_features import LGBMFeatureBuilder, tabular_columns, categorical_indices

N_TAB = len(tabular_columns(True))
CAT_IDX = categorical_indices(True)

def lgbm_matrix(fb, df):
    tab = fb.transform(df)[:, :N_TAB].toarray()
    return np.hstack([tab, df[SIDE].to_numpy(dtype=float)])

_cache = {}
def lgbm_fit_predict(params):
    def fit_predict(Xtr, ytr, Xva, seed):
        key = (len(Xtr), Xva["video_id"].iloc[0], seed)
        if key not in _cache:                      # dựng ma trận một lần cho mỗi fold
            fb = LGBMFeatureBuilder(use_channel=True).fit(Xtr)
            Xb = blank_history(Xtr, SIDE, frac=0.15, key=Xtr["video_id"], seed=seed)
            _cache[key] = (lgbm_matrix(fb, Xb), lgbm_matrix(fb, Xva))
        Mtr, Mva = _cache[key]
        m = lgb.LGBMClassifier(random_state=seed, verbose=-1, n_jobs=2, subsample_freq=1, **params)
        m.fit(Mtr, ytr, categorical_feature=CAT_IDX)
        return m.predict_proba(Mva)[:, 1]
    return fit_predict
```

Nếu đổi `SIDE` thì xóa `_cache` (`_cache.clear()`).

### `blank_history` để làm gì

Kênh mới hoặc lỗi API khi chạy thật khiến mọi cột lịch sử là NaN, mà train chỉ có 171 dòng như vậy. Không xử lý thì mô hình có lịch sử còn kém hơn mô hình không có (PR-AUC 0,29 so với 0,31). `blank_history` xóa trắng lịch sử của 15% dòng **train của mỗi fold** để mô hình học cả trường hợp này. Không bao giờ áp dụng cho validation hay test.

## 5. Quy trình tuning

### Ba quy tắc bắt buộc

1. **Fold lấy từ file**, không dùng `StratifiedKFold` hay `StratifiedGroupKFold` trong notebook. Bộ chia có seed xáo lại fold khi chỉ bỏ một dòng.
2. **Không early stopping trên fold validation.** Nó làm PR-AUC đẹp hơn thật khoảng 0,008, lớn hơn cả mức nhiễu. Coi `n_estimators` là một tham số tìm kiếm.
3. **Không dùng tập test để chọn bất cứ thứ gì.** Test chỉ chấm một lần ở bước cuối.

### Bước 1 — Tìm kiếm trên một cách chia

```python
import optuna

def objective(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        num_leaves=trial.suggest_int("num_leaves", 7, 63),
        min_child_samples=trial.suggest_int("min_child_samples", 20, 300),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
    )
    res = cv_score(train, y, groups, lgbm_fit_predict(params), folds)
    for k in ("ap_pooled", "auc", "wc_auc", "logloss"):
        trial.set_user_attr(k, res[k])
    return res["ap_fold_mean"]                     # PR-AUC trung bình 5 fold

study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=20))
study.enqueue_trial(dict(n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=50,
                         subsample=0.8, colsample_bytree=0.7, reg_lambda=5))   # cấu hình mốc
study.optimize(objective, n_trials=100)
```

Không gian tìm kiếm cho XGBoost:

```python
params = dict(
    n_estimators=trial.suggest_int("n_estimators", 100, 800, step=50),
    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
    max_depth=trial.suggest_int("max_depth", 2, 8),
    min_child_weight=trial.suggest_float("min_child_weight", 1, 50, log=True),
    subsample=trial.suggest_float("subsample", 0.5, 1.0),
    colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
    reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
    gamma=trial.suggest_float("gamma", 0, 5),
)
```

Ghi chú:

- **Bỏ `scale_pos_weight`.** Nó không tăng PR-AUC và làm xác suất sai lệch.
- Nếu tham số tốt nhất chạm biên thì nới biên rồi chạy tiếp. Lần trước `max_depth` của XGBoost và 4 tham số của LightGBM đều chạm biên.
- Không dùng pruner, hoặc dùng `MedianPruner(n_warmup_steps=2)`. Loại sau fold đầu sẽ bỏ nhầm cấu hình tốt.
- Hai cấu hình chênh nhau dưới **0,007** trên một cách chia là hòa (`TIE_1X5`).
- Cấu hình mốc đã rất khó thắng: trong 28 cấu hình ngẫu nhiên chỉ 3 cái hơn nó, nhiều nhất +0,004. Lợi ích chính đến từ đặc trưng, không phải siêu tham số.

### Bước 2 — Xác nhận trên ba cách chia

Lấy 5–8 trial tốt nhất **cộng cấu hình mốc**, chấm lại mỗi cái trên cả ba cách chia:

```python
r3 = cv_score_repeated(train, y, groups, lgbm_fit_predict(best_params), folds)
print(r3["ap_fold_mean"], r3["ap_pooled"], r3["auc"], r3["wc_auc"])
```

- Chọn cấu hình có `ap_fold_mean` cao nhất. Chênh dưới **0,004** (`TIE_3X5`) là hòa: khi hòa chọn cái có log-loss thấp hơn, rồi đến mô hình nhỏ hơn.
- `wc_auc` (AUC trong từng kênh) không được giảm quá 0,004 so với cấu hình mốc.
- **Con số ghi vào báo cáo là con số của bước này**, không phải `study.best_value` (bị thổi lên khoảng 0,003–0,006 do chọn cái tốt nhất trong nhiều lần thử).

### Bước 3 — Hiệu chuẩn và ngưỡng

Dùng dự đoán out-of-fold của cấu hình đã chọn trên cách chia `fold`:

```python
res = r3["runs"][0]
oof, fold_id = res["oof"], res["fold"]

print(crossfit_calibration_report(y, oof, fold_id))        # log-loss, Brier trước và sau hiệu chuẩn
cal = fit_platt(y, oof)                                    # bộ hiệu chuẩn cuối cùng
thr = f1_threshold(y, apply_platt(cal, oof))               # ngưỡng F1 trên xác suất đã hiệu chuẩn
print(crossfit_threshold_report(y, oof, fold_id))          # F1, precision, recall trung thực theo fold
```

- Dùng hiệu chuẩn Platt, không dùng isotonic (isotonic kém hơn khi đánh giá đúng cách và làm giảm PR-AUC).
- Không lấy ngưỡng từ OOF chia ngẫu nhiên hay từ test. Hai ngưỡng đang lưu trong `backend/model` (0,343 và 0,461) cho F1 trên kênh mới chỉ 0,33 và 0,31.

### Bước 4 — Báo cáo theo lát

```python
print(slice_report(y, oof, groups, {
    "newest20": meta.is_newest20 == 1,       # 20 video mới nhất mỗi kênh: giống lúc chạy thật nhất
    "hist_n>=150": meta.hist_n >= 150,
    "hist_n<20": meta.hist_n < 20,
    "floor_free": meta.ch_floor_bound == 0,  # kênh mà ngưỡng 10.000 lượt xem không quyết định nhãn
}))
print(channel_bootstrap_ci(y, oof, groups, B=500))          # khoảng tin cậy 95% của PR-AUC
```

Điểm trung bình dự đoán trên lát `newest20` thường cao hơn tỷ lệ viral thật ở đó. Ghi con số này vào báo cáo để nhóm quyết định có hiệu chuẩn riêng cho video mới hay không.

### Bước 5 — Mô hình cuối và tập test

1. Huấn luyện trên toàn bộ train với cấu hình đã chọn, lấy trung bình 3–5 seed.
2. Chấm tập test **đúng một lần**, với siêu tham số, bộ hiệu chuẩn và ngưỡng đã chốt.
3. Lưu vào file meta: danh sách đặc trưng, hệ số hiệu chuẩn, ngưỡng, và mã SHA-256 của `channel_folds.csv` (xem `data/processed/SHA256SUMS`).

## 6. Bảng kết quả cần nộp

Mỗi mô hình báo cáo hai khối:

| Khối | Nguồn | Chỉ số |
|---|---|---|
| **Kênh mới (chính)** | OOF chia theo kênh, bước 2 | PR-AUC kèm khoảng tin cậy, ROC-AUC, AUC trong kênh, F1/precision/recall, log-loss trước và sau hiệu chuẩn, PR-AUC trên `newest20` |
| Kênh đã biết (phụ) | Tập test | PR-AUC, ROC-AUC, F1 |

Kèm một dòng mốc cho mỗi cấu hình đặc trưng (có và không có `VIEW_HIST_COLS`). Không so sánh các nhóm đặc trưng bằng tập test: thêm `h_*` chỉ đổi PR-AUC test +0,003 nhưng đổi PR-AUC kênh mới +0,04 đến +0,06.

Số tham khảo đã đo khi chạy thử (chưa tuning kỹ, dùng `HIST_COLS`, có `blank_history`):

| Mô hình | PR-AUC kênh mới | ROC-AUC | AUC trong kênh |
|---|---|---|---|
| XGBoost, 37 cột + `HIST_COLS`, một cách chia | 0,311 | 0,648 | 0,607 |
| LightGBM, 29 cột bảng + `HIST_COLS`, ba cách chia | 0,353 | 0,699 | 0,629 |

## 7. Kiểm tra trước khi bắt đầu

```bash
uv run python -m module3.shared_data --check   # file phụ còn khớp dữ liệu gốc
uv run python tests/test_shared_data.py        # không nhìn trước tương lai, fold cố định, chặn cột cấm
```

Máy ít RAM thì để `n_jobs=2` và không chạy hai notebook cùng lúc.
