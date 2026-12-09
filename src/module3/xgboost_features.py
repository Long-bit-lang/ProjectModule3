
import numpy as np
import pandas as pd

NUM_COLS = [
    "duration_sec",
    "log_duration",
    "tag_count",
    "title_char_len",
    "title_word_count",
    "desc_visible_len",
    "desc_word_count",
    "tags_missing",
    "title_has_number",
    "title_exclamations",
    "title_questions",
    "tags_per_title_word",
    "desc_to_title_ratio",
    "tags_per_minute",
    "title_words_per_minute",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "channel_age_days"
]

CAT_COLS = [
    "channel_country",
    "definition",
    "made_for_kids",
    "default_language"
]

TE_COLS = [
    "category_name",
    "category_language"
]


def make_features(df):
    z = pd.DataFrame(index=df.index)

    title = df["title"].fillna("").astype(str)
    desc = df["description"].fillna("").astype(str)

    duration = pd.to_numeric(
        df["duration_sec"], errors="coerce"
    ).clip(lower=0)

    tag_count = pd.to_numeric(
        df["tag_count"], errors="coerce"
    )

    # 1. Basic features
    z["duration_sec"] = duration
    z["log_duration"] = np.log1p(duration)
    z["tag_count"] = tag_count

    z["title_char_len"] = title.str.len()
    z["title_word_count"] = title.str.split().str.len()

    z["desc_visible_len"] = desc.str.len()
    z["desc_word_count"] = desc.str.split().str.len()

    if "tags" in df.columns:
        tags_raw = df["tags"]
        z["tags_missing"] = (
            tags_raw.isna() | (tags_raw.astype(str).str.strip() == "")
        ).astype(int)
    else:
        z["tags_missing"] = 1
    z["title_has_number"] = (
        title.str.contains(r"\d").astype(int)
    )

    z["title_exclamations"] = title.str.count("!")
    z["title_questions"] = title.str.count(r"\?")

    # 2. Interaction Ratios
    z["tags_per_title_word"] = (
        tag_count / (z["title_word_count"] + 1)
    )

    z["desc_to_title_ratio"] = (
        z["desc_visible_len"] / (z["title_char_len"] + 1)
    )

    z["tags_per_minute"] = (
        tag_count / (duration / 60 + 1)
    )

    z["title_words_per_minute"] = (
        z["title_word_count"] / (duration / 60 + 1)
    )

    # 3. Datetime
    published = pd.to_datetime(
        df["published_at"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    created = pd.to_datetime(
        df["channel_published_at"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    local = published.dt.tz_convert("Asia/Ho_Chi_Minh")

    hour = local.dt.hour + local.dt.minute / 60
    dow = local.dt.day_of_week

    # 4. Cyclical Encoding
    z["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    z["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    z["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    z["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    z["is_weekend"] = dow.ge(5).astype(int)

    z["channel_age_days"] = (
        (published - created).dt.total_seconds() / 86400
    ).clip(lower=0)

    # 5. Categorical
    for col in CAT_COLS + ["category_name"]:
        z[col] = (
            df[col].astype("string")
            .fillna("__MISSING__").astype(str)
        )

    z["category_language"] = (
        z["category_name"] + "__" + z["default_language"]
    )

    return z
