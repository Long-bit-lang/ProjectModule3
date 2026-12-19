"""Tier 2 — Streamlit Frontend UI for Viral Content Intelligence (2-Tier Architecture).

Design system generated via ui-ux-pro-max (Data-Dense Dashboard / App Shell, density 7):
- Semantic CSS tokens (--color-primary #1E40AF, --color-background #F8FAFC, WCAG >= 4.5:1)
- Fira Sans UI body + Fira Code tabular numerals
- Consistent outline SVG icons (zero emojis as UI icons), aria-hidden on decorative glyphs
- Strict 2-Tier separation: communicates exclusively with Tier 1 FastAPI over HTTP JSON.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

CATEGORIES = [
    "Science & Technology",
    "Gaming",
    "Entertainment",
    "Music",
    "Education",
    "People & Blogs",
    "Howto & Style",
    "Comedy",
    "Film & Animation",
    "News & Politics",
    "Sports",
    "Travel & Events",
]

WEEKDAY_OPTIONS = [
    (0, "Thứ 2"),
    (1, "Thứ 3"),
    (2, "Thứ 4"),
    (3, "Thứ 5"),
    (4, "Thứ 6"),
    (5, "Thứ 7"),
    (6, "Chủ nhật"),
]

# Outline Heroicons/Lucide-style SVG icon registry (stroke-width 1.75, decorative aria-hidden)
ICONS: dict[str, str] = {
    "activity": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>'
    ),
    "trending_up": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"></polyline>'
        '<polyline points="17 6 23 6 23 12"></polyline></svg>'
    ),
    "minus_circle": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"></circle><line x1="8" y1="12" x2="16" y2="12"></line></svg>'
    ),
    "bar_chart": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="18" y1="20" x2="18" y2="10"></line>'
        '<line x1="12" y1="20" x2="12" y2="4"></line>'
        '<line x1="6" y1="20" x2="6" y2="14"></line></svg>'
    ),
    "sliders": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<line x1="4" y1="21" x2="4" y2="14"></line><line x1="4" y1="10" x2="4" y2="3"></line>'
        '<line x1="12" y1="21" x2="12" y2="12"></line><line x1="12" y1="8" x2="12" y2="3"></line>'
        '<line x1="20" y1="21" x2="20" y2="16"></line><line x1="20" y1="12" x2="20" y2="3"></line>'
        '<line x1="1" y1="14" x2="7" y2="14"></line><line x1="9" y1="8" x2="15" y2="8"></line>'
        '<line x1="17" y1="16" x2="23" y2="16"></line></svg>'
    ),
    "bulb": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M9 18h6"></path><path d="M10 22h4"></path>'
        '<path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"></path></svg>'
    ),
    "layers": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>'
        '<polyline points="2 17 12 22 22 17"></polyline>'
        '<polyline points="2 12 12 17 22 12"></polyline></svg>'
    ),
    "empty_chart": (
        '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#1E40AF" '
        'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="18" height="18" rx="2"></rect>'
        '<path d="M7 15l4-4 3 3 4-5"></path></svg>'
    ),
}

PRESETS: dict[str, dict[str, Any]] = {
    "tech_viral": {
        "button": "Công nghệ / AI · Viral",
        "caption": "Tutorial tự động hóa, giờ vàng cuối tuần, đầy đủ timestamps & tags",
        "data": {
            "title": "Cài đặt n8n lên TVBox chỉ 250K và chạy flow Upload YouTube tự động 2026!",
            "description": (
                "Hướng dẫn chi tiết cách tận dụng TVBox cũ giá chỉ 250K để cài đặt n8n tự động hóa toàn bộ quy trình "
                "lên lịch và upload video YouTube hoàn toàn miễn phí.\n"
                "00:00 Giới thiệu mô hình tự động hóa\n"
                "02:30 Chuẩn bị phần cứng TVBox và cài Armbian\n"
                "08:15 Cấu hình Docker & n8n workflow\n"
                "15:40 Demo upload video tự động thành công\n"
                "Tài liệu & Docker Compose: https://example.com/n8n-tvbox\n"
                "#n8n #automation #ai #youtube #congnghe"
            ),
            "tags": "n8n|tu dong hoa|ai automation|tvbox|docker|upload youtube|huong dan n8n|cong nghe|kiem tien youtube|workflow|homelab|self host|chatgpt|ai 2026|tech review",
            "category_name": "Science & Technology",
            "duration_min": 20,
            "duration_sec_rem": 41,
            "publish_hour": 19,
            "publish_dayofweek": 5,
            "channel_subscribers": 53100,
            "channel_total_views": 8400000,
            "channel_video_count": 145,
            "channel_age_days": 1180,
            "definition": "hd",
            "caption": True,
            "licensed_content": True,
            "made_for_kids": False,
            "channel_country": "VN",
            "default_language": "vi",
            "default_audio_language": "vi",
        },
    },
    "gaming_viral": {
        "button": "Esports / Gaming · Viral",
        "caption": "Sự kiện Playoff giải đấu lớn, kênh gaming quy mô vừa-lớn",
        "data": {
            "title": "EWC 2026 | CS2 | NGÀY 6 VÒNG PLAYOFF - STREAM B | Trận đấu kịch tính!",
            "description": (
                "Trực tiếp Vòng Playoff giải đấu Esports World Cup 2026 bộ môn CS2 với bình luận tiếng Việt cực cháy.\n"
                "00:00 Khai mạc & nhận định đội hình\n"
                "18:20 Map 1 - Mirage căng thẳng\n"
                "54:10 Map 2 - Inferno nghẹt thở\n"
                "Theo dõi lịch thi đấu: https://example.com/ewc2026\n"
                "#ewc2026 #cs2 #esports #gaming #highlight"
            ),
            "tags": "ewc 2026|cs2|esports|playoff|gaming|highlight|livestream|counter strike|fps|giai dau|cs2 vietnam|esports world cup|pro play|tournament|stream b|binh luan tieng viet",
            "category_name": "Gaming",
            "duration_min": 45,
            "duration_sec_rem": 30,
            "publish_hour": 20,
            "publish_dayofweek": 6,
            "channel_subscribers": 194000,
            "channel_total_views": 42000000,
            "channel_video_count": 320,
            "channel_age_days": 1650,
            "definition": "hd",
            "caption": False,
            "licensed_content": True,
            "made_for_kids": False,
            "channel_country": "VN",
            "default_language": "vi",
            "default_audio_language": "vi",
        },
    },
    "entertainment_viral": {
        "button": "Giải trí / Show · Viral",
        "caption": "Tập phát sóng giờ vàng, kênh giải trí lớn, nhiều từ khóa trending",
        "data": {
            "title": "2 Ngày 1 Đêm Mùa 5 | Tập 108: HIEUTHUHAI giận Dương Lâm, thử thách bất ngờ khiến dàn cast vỡ òa!",
            "description": (
                "2 Ngày 1 Đêm Mùa 5 | Tập 108 phát sóng khung giờ vàng Chủ nhật với hàng loạt thử thách lầy lội.\n"
                "00:00 Điểm nhấn tập trước\n"
                "12:45 Thử thách ăn trưa có 1-0-2\n"
                "48:30 Đại chiến buổi tối siêu hài hước\n"
                "Đăng ký kênh ngay: https://example.com/subscribe\n"
                "#2ngay1dem #giaitri #gameshow #xuhuong"
            ),
            "tags": "dong tay promotion|2 ngay 1 dem|2 ngày 1 đêm việt nam|trường giang|kiều minh tuấn|cris phan|dương lâm|lê dương bảo lâm|ngô kiến huy|hieuthuhai|2 ngày 1 đêm mùa 5|2n1d mùa 5|gameshow|giai tri|hai huoc|xuhuong|trending",
            "category_name": "Entertainment",
            "duration_min": 114,
            "duration_sec_rem": 31,
            "publish_hour": 20,
            "publish_dayofweek": 6,
            "channel_subscribers": 9840000,
            "channel_total_views": 6776118194,
            "channel_video_count": 8733,
            "channel_age_days": 4344,
            "definition": "hd",
            "caption": False,
            "licensed_content": True,
            "made_for_kids": False,
            "channel_country": "VN",
            "default_language": "vi",
            "default_audio_language": "vi",
        },
    },
    "normal_video": {
        "button": "Video thường · Chưa tối ưu",
        "caption": "Tiêu đề khô khan, thiếu tags, mô tả ngắn, đăng sáng sớm ngày thường",
        "data": {
            "title": "Lập trình Scratch cho Giáo viên - Bài 5: Tổng kết",
            "description": "Video tổng kết bài 5 khóa học cơ bản.",
            "tags": "",
            "category_name": "Science & Technology",
            "duration_min": 57,
            "duration_sec_rem": 18,
            "publish_hour": 8,
            "publish_dayofweek": 1,
            "channel_subscribers": 1160,
            "channel_total_views": 48000,
            "channel_video_count": 68,
            "channel_age_days": 420,
            "definition": "hd",
            "caption": False,
            "licensed_content": False,
            "made_for_kids": False,
            "channel_country": "VN",
            "default_language": "vi",
            "default_audio_language": "",
        },
    },
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');

        :root {
            --color-primary: #1E40AF;
            --color-on-primary: #FFFFFF;
            --color-secondary: #3B82F6;
            --color-accent: #D97706;
            --color-background: #F8FAFC;
            --color-foreground: #0F172A;
            --color-heading: #1E3A8A;
            --color-card: #FFFFFF;
            --color-muted: #E9EEF6;
            --color-muted-foreground: #475569;
            --color-border: #DBEAFE;
            --color-border-strong: #BFDBFE;
            --color-positive: #047857;
            --color-positive-bg: #ECFDF5;
            --color-positive-border: #6EE7B7;
            --color-negative: #B91C1C;
            --color-negative-bg: #FEF2F2;
            --color-negative-border: #FCA5A5;
            --color-warn: #B45309;
            --color-warn-bg: #FFFBEB;
            --color-warn-border: #FCD34D;
            --color-ring: #1E40AF;
            --font-heading: 'Fira Code', ui-monospace, SFMono-Regular, monospace;
            --font-body: 'Fira Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --space-xs: 4px;
            --space-sm: 8px;
            --space-md: 16px;
            --space-lg: 24px;
            --radius-sm: 6px;
            --radius-md: 10px;
            --radius-lg: 14px;
            --transition-fast: 180ms ease;
        }

        html, body, [class*="css"] {
            font-family: var(--font-body);
            color: var(--color-foreground);
            line-height: 1.5;
        }

        .block-container {
            padding-top: var(--space-lg);
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }

        /* Focus & pointer polish */
        button, a, [role="button"] {
            cursor: pointer;
        }
        button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
            outline: 2px solid var(--color-ring) !important;
            outline-offset: 2px !important;
        }

        /* App Shell Top Bar (Data-Dense, non-ornate) */
        .app-topbar {
            background: var(--color-card);
            border: 1px solid var(--color-border);
            border-left: 4px solid var(--color-primary);
            border-radius: var(--radius-lg);
            padding: 1rem 1.35rem;
            margin-bottom: var(--space-md);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.85rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .brand-row {
            display: flex;
            align-items: center;
            gap: 0.7rem;
        }
        .brand-mark {
            width: 36px;
            height: 36px;
            border-radius: var(--radius-md);
            background: var(--color-primary);
            color: var(--color-on-primary);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .app-title {
            font-family: var(--font-body);
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--color-heading);
            margin: 0;
            line-height: 1.25;
        }
        .app-subtitle {
            font-size: 0.85rem;
            color: var(--color-muted-foreground);
            margin: 2px 0 0 0;
        }

        /* Live Backend Status Pill */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.4rem 0.85rem;
            border-radius: 999px;
            font-family: var(--font-heading);
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .status-ok {
            background: var(--color-positive-bg);
            border: 1px solid var(--color-positive-border);
            color: var(--color-positive);
        }
        .status-err {
            background: var(--color-negative-bg);
            border: 1px solid var(--color-negative-border);
            color: var(--color-negative);
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .dot-ok { background: var(--color-positive); }
        .dot-err { background: var(--color-negative); }

        /* Section headers with consistent SVG icon alignment */
        .section-heading {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--color-heading);
            margin: 0.2rem 0 0.65rem 0;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid var(--color-border);
        }

        /* Live metadata chip strip */
        .meta-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin: 0.35rem 0 0.75rem 0;
        }
        .meta-chip {
            font-size: 0.78rem;
            background: var(--color-muted);
            color: var(--color-foreground);
            border: 1px solid var(--color-border);
            padding: 0.2rem 0.55rem;
            border-radius: var(--radius-sm);
        }
        .meta-chip strong {
            font-family: var(--font-heading);
            color: var(--color-heading);
        }

        /* Verdict Panel */
        .verdict-card {
            background: var(--color-card);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-lg);
            padding: 1.2rem 1.35rem;
            margin-bottom: var(--space-md);
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .verdict-viral {
            border-left: 4px solid var(--color-positive);
            background: linear-gradient(135deg, var(--color-positive-bg) 0%, var(--color-card) 55%);
        }
        .verdict-normal {
            border-left: 4px solid var(--color-warn);
            background: linear-gradient(135deg, var(--color-warn-bg) 0%, var(--color-card) 55%);
        }
        .verdict-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .verdict-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .badge-viral {
            background: var(--color-positive);
            color: var(--color-on-primary);
        }
        .badge-normal {
            background: var(--color-warn);
            color: var(--color-on-primary);
        }
        .delta-chip {
            font-family: var(--font-heading);
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--color-muted-foreground);
        }
        .prob-big {
            font-family: var(--font-heading);
            font-size: 2.35rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin: 0.5rem 0 0.25rem 0;
            color: var(--color-foreground);
        }
        .prob-summary {
            font-size: 0.88rem;
            color: var(--color-muted-foreground);
        }
        .prob-bar-wrap {
            position: relative;
            height: 12px;
            background: var(--color-muted);
            border-radius: 999px;
            margin: 0.85rem 0 0.45rem 0;
        }
        .prob-bar-fill {
            height: 100%;
            border-radius: 999px;
            transition: width var(--transition-fast);
        }
        .prob-threshold-pin {
            position: absolute;
            top: -5px;
            bottom: -5px;
            width: 3px;
            background: var(--color-foreground);
            border-radius: 2px;
        }
        .prob-scale {
            display: flex;
            justify-content: space-between;
            font-family: var(--font-heading);
            font-size: 0.75rem;
            color: var(--color-muted-foreground);
        }

        /* KPI Grid */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: var(--space-sm);
            margin-bottom: var(--space-md);
        }
        .kpi-tile {
            background: var(--color-card);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 0.75rem 0.85rem;
            transition: border-color var(--transition-fast);
        }
        .kpi-tile:hover {
            border-color: var(--color-secondary);
        }
        .kpi-name {
            font-size: 0.75rem;
            color: var(--color-muted-foreground);
            font-weight: 600;
        }
        .kpi-val {
            font-family: var(--font-heading);
            font-size: 1.12rem;
            font-weight: 700;
            color: var(--color-heading);
            margin-top: 0.2rem;
        }

        /* Recommendation cards (explicit text priority badges, not color-only) */
        .tip-card {
            background: var(--color-card);
            border: 1px solid var(--color-border);
            border-radius: var(--radius-md);
            padding: 0.85rem 1rem;
            margin-bottom: var(--space-sm);
        }
        .tip-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.3rem;
            flex-wrap: wrap;
        }
        .tip-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: var(--color-foreground);
        }
        .prio-badge {
            font-family: var(--font-heading);
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .prio-high {
            background: var(--color-negative-bg);
            color: var(--color-negative);
            border: 1px solid var(--color-negative-border);
        }
        .prio-medium {
            background: var(--color-warn-bg);
            color: var(--color-warn);
            border: 1px solid var(--color-warn-border);
        }
        .prio-low {
            background: var(--color-positive-bg);
            color: var(--color-positive);
            border: 1px solid var(--color-positive-border);
        }
        .tip-detail {
            font-size: 0.85rem;
            color: var(--color-muted-foreground);
            line-height: 1.5;
        }

        /* Empty state */
        .empty-state {
            background: var(--color-card);
            border: 1px dashed var(--color-border-strong);
            border-radius: var(--radius-lg);
            text-align: center;
            padding: 2.75rem 1.5rem;
        }
        .empty-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--color-heading);
            margin: 0.65rem 0 0.35rem 0;
        }
        .empty-desc {
            font-size: 0.88rem;
            color: var(--color-muted-foreground);
            max-width: 440px;
            margin: 0 auto;
        }

        /* Responsive breakpoints (375px / 768px) */
        @media (max-width: 768px) {
            .kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .app-topbar {
                padding: 0.85rem 1rem;
            }
            .prob-big {
                font-size: 1.95rem;
            }
        }

        /* Respect user reduced-motion preference */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                transition-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _get_sessions() -> dict[str, requests.Session]:
    """Reuse keep-alive HTTP sessions across reruns (local bypasses env proxy)."""
    local_sess = requests.Session()
    local_sess.trust_env = False
    remote_sess = requests.Session()
    return {"local": local_sess, "remote": remote_sess}


def _http_session(api_url: str) -> requests.Session:
    sessions = _get_sessions()
    if "localhost" in api_url or "127.0.0.1" in api_url:
        return sessions["local"]
    return sessions["remote"]


def fetch_health(api_url: str) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = _http_session(api_url).get(f"{api_url}/health", timeout=3.0)
        resp.raise_for_status()
        data = resp.json()
        return bool(data.get("model_loaded", False)), data
    except Exception as exc:
        return False, str(exc)


def call_predict(api_url: str, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, float, str | None]:
    t0 = time.perf_counter()
    try:
        resp = _http_session(api_url).post(f"{api_url}/predict", json=payload, timeout=10.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            try:
                err_detail = resp.json().get("detail", resp.text)
            except Exception:
                err_detail = resp.text
            return None, elapsed_ms, f"HTTP {resp.status_code}: {err_detail}"
        return resp.json(), elapsed_ms, None
    except requests.exceptions.ConnectionError:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return None, elapsed_ms, (
            f"Không thể kết nối tới Backend API tại `{api_url}`. "
            "Khởi động Tầng 1 bằng lệnh: `uv run --group backend uvicorn backend.main:app --reload --port 8000`"
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return None, elapsed_ms, str(exc)


def apply_preset(preset_key: str) -> None:
    preset_data = PRESETS[preset_key]["data"]
    for k, v in preset_data.items():
        st.session_state[f"form_{k}"] = v
    st.session_state["active_preset"] = preset_key


def init_state() -> None:
    if "initialized" not in st.session_state:
        apply_preset("tech_viral")
        st.session_state["last_result"] = None
        st.session_state["last_payload"] = None
        st.session_state["last_roundtrip_ms"] = None
        st.session_state["initialized"] = True


def render_shap_chart(top_features: list[dict[str, Any]], direction_filter: str) -> None:
    if not top_features:
        st.info("Mô hình không trả về danh sách đóng góp đặc trưng.")
        return

    chart_df = pd.DataFrame(top_features)
    if direction_filter == "Tăng Viral (+)":
        chart_df = chart_df[chart_df["direction"] == "positive"]
    elif direction_filter == "Giảm Viral (-)":
        chart_df = chart_df[chart_df["direction"] == "negative"]

    if chart_df.empty:
        st.info(f"Không có đặc trưng nào thuộc nhóm '{direction_filter}' trong top trả về.")
        return

    chart_df = chart_df.copy()
    chart_df["impact_label"] = chart_df["direction"].map(
        {"positive": "+ Tăng khả năng Viral", "negative": "- Giảm khả năng Viral"}
    )
    chart_df["signed_text"] = chart_df["contribution"].map(lambda x: f"{x:+.3f}")
    chart_df["abs_val"] = chart_df["contribution"].abs()
    chart_df = chart_df.sort_values("abs_val", ascending=False)

    max_abs = max(float(chart_df["abs_val"].max()), 0.15)
    domain_pad = max_abs * 1.32

    base = alt.Chart(chart_df).encode(
        y=alt.Y(
            "label_vi:N",
            sort=alt.EncodingSortField(field="abs_val", order="descending"),
            title=None,
            axis=alt.Axis(labelLimit=240, labelFontSize=12, labelColor="#0F172A", labelFont="Fira Sans"),
        ),
        x=alt.X(
            "contribution:Q",
            title="Mức đóng góp TreeSHAP (log-odds)",
            scale=alt.Scale(domain=[-domain_pad, domain_pad]),
            axis=alt.Axis(
                grid=True,
                gridColor="#E9EEF6",
                titleColor="#475569",
                labelColor="#475569",
                labelFont="Fira Code",
            ),
        ),
    )

    bars = base.mark_bar(cornerRadius=3, height=20).encode(
        color=alt.Color(
            "impact_label:N",
            scale=alt.Scale(
                domain=["+ Tăng khả năng Viral", "- Giảm khả năng Viral"],
                range=["#059669", "#DC2626"],
            ),
            legend=alt.Legend(title=None, orient="top", direction="horizontal", labelFont="Fira Sans"),
        ),
        tooltip=[
            alt.Tooltip("label_vi:N", title="Đặc trưng"),
            alt.Tooltip("value_display:N", title="Giá trị đầu vào"),
            alt.Tooltip("contribution:Q", title="SHAP (log-odds)", format="+.4f"),
            alt.Tooltip("impact_label:N", title="Tác động"),
            alt.Tooltip("feature:N", title="Mã cột"),
        ],
    )

    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#475569", strokeDash=[3, 3]).encode(x="x:Q")

    text_pos = (
        base.transform_filter(alt.datum.contribution >= 0)
        .mark_text(align="left", dx=5, fontSize=11, font="Fira Code", fontWeight="bold", color="#047857")
        .encode(text="signed_text:N")
    )
    text_neg = (
        base.transform_filter(alt.datum.contribution < 0)
        .mark_text(align="right", dx=-5, fontSize=11, font="Fira Code", fontWeight="bold", color="#B91C1C")
        .encode(text="signed_text:N")
    )

    chart = (
        (bars + zero_rule + text_pos + text_neg)
        .properties(height=max(220, len(chart_df) * 32))
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Viral Content Intelligence — Pre-Publish Analytics",
        page_icon=":material/monitoring:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    init_state()

    # Sidebar: Tier-1 endpoint configuration & architecture summary
    with st.sidebar:
        st.markdown("#### Cấu hình Kiến trúc 2 Tầng")
        api_url = st.text_input(
            "Backend API URL (FastAPI)",
            value=DEFAULT_API_URL,
            help="Địa chỉ Tầng 1 (FastAPI server). Mặc định http://localhost:8000",
        ).rstrip("/")
        if st.button("Kiểm tra kết nối /health", width="stretch"):
            st.rerun()

        st.divider()
        st.markdown(
            """
            **Kiến trúc 2 Tầng tách biệt:**
            - **Tầng 1 (Backend):** FastAPI + `best_model.joblib` + Exact TreeSHAP (`GET /health`, `POST /predict`)
            - **Tầng 2 (Frontend):** Streamlit giao tiếp thuần qua HTTP JSON
            """
        )

    healthy, health_info = fetch_health(api_url)
    if healthy and isinstance(health_info, dict):
        pill_html = (
            f'<div class="status-pill status-ok" role="status">'
            f'<span class="status-dot dot-ok" aria-hidden="true"></span>'
            f'API Online · {health_info.get("model_path", "best_model.joblib")} · '
            f'Threshold {health_info.get("threshold", 0.343) * 100:.1f}%'
            f"</div>"
        )
    else:
        pill_html = (
            '<div class="status-pill status-err" role="status">'
            '<span class="status-dot dot-err" aria-hidden="true"></span>'
            "API Offline · Cổng 8000 chưa chạy"
            "</div>"
        )

    # App Shell Top Bar
    st.markdown(
        f"""
        <header class="app-topbar">
            <div class="brand-row">
                <div class="brand-mark">{ICONS["activity"]}</div>
                <div>
                    <h1 class="app-title">Viral Content Intelligence</h1>
                    <p class="app-subtitle">Hệ thống dự đoán tiềm năng Viral Hit trước khi phát hành · Kiến trúc 2 Tầng (FastAPI + Streamlit)</p>
                </div>
            </div>
            <div>{pill_html}</div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    if not healthy:
        st.error(
            f"Chưa kết nối được Tầng 1 Backend API (`{api_url}/health`). "
            "Mở terminal khác và chạy: `uv run --group backend uvicorn backend.main:app --reload --port 8000`"
        )

    # Preset Toolbar
    st.markdown(
        f'<div class="section-heading">{ICONS["layers"]} Dữ liệu mẫu thử nhanh (Presets)</div>',
        unsafe_allow_html=True,
    )
    pcols = st.columns(len(PRESETS))
    for col, (pkey, pinfo) in zip(pcols, PRESETS.items()):
        with col:
            is_active = st.session_state.get("active_preset") == pkey
            btn_type = "primary" if is_active else "secondary"
            if st.button(pinfo["button"], key=f"btn_{pkey}", type=btn_type, width="stretch", help=pinfo["caption"]):
                apply_preset(pkey)
                st.rerun()

    st.write("")

    # Main 2-Column Workspace
    left_col, right_col = st.columns([1.0, 1.18], gap="large")

    with left_col:
        st.markdown(
            f'<div class="section-heading">{ICONS["sliders"]} 1. Nội dung & lịch phát hành</div>',
            unsafe_allow_html=True,
        )

        title = st.text_input(
            "Tiêu đề video *",
            key="form_title",
            placeholder="Nhập tiêu đề video dự kiến...",
        )
        if not title.strip():
            st.caption("Vui lòng nhập tiêu đề video (tối thiểu 1 ký tự) để kích hoạt dự đoán.")

        description = st.text_area(
            "Mô tả video (Description)",
            key="form_description",
            height=130,
            placeholder="Nhập mô tả chi tiết, timestamps (00:00...), liên kết và hashtag...",
        )

        tags_raw = st.text_input(
            "Thẻ Tags (phân tách bằng dấu phẩy `,` hoặc `|`)",
            key="form_tags",
            placeholder="youtube, ai, cong nghe, huong dan...",
        )

        # Live feature preview chips
        flat_desc = re.sub(r"\s+", " ", re.sub(r"[\r\n\t]+", " ", description or "")).strip()
        tag_items = [t.strip() for t in (tags_raw.split("|") if "|" in tags_raw else tags_raw.split(",")) if t.strip()]
        n_urls = len(re.findall(r"https?://", flat_desc))
        n_hash = len(re.findall(r"#\w+", flat_desc))
        has_ts = bool(re.search(r"\b\d{1,2}:\d{2}\b", flat_desc))

        st.markdown(
            f"""
            <div class="meta-strip">
                <span class="meta-chip">Tiêu đề: <strong>{len(title.strip())}</strong> ký tự</span>
                <span class="meta-chip">Mô tả: <strong>{len(flat_desc)}</strong> ký tự</span>
                <span class="meta-chip">Tags: <strong>{len(tag_items)}</strong></span>
                <span class="meta-chip">Hashtags: <strong>{n_hash}</strong></span>
                <span class="meta-chip">URLs: <strong>{n_urls}</strong></span>
                <span class="meta-chip">Timestamps: <strong>{"Có" if has_ts else "Không"}</strong></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns([1.4, 0.8, 0.8])
        with c1:
            category_name = st.selectbox("Danh mục YouTube", CATEGORIES, key="form_category_name")
        with c2:
            dur_min = st.number_input("Thời lượng (phút)", min_value=0, max_value=1440, step=1, key="form_duration_min")
        with c3:
            dur_sec_rem = st.number_input("Giây", min_value=0, max_value=59, step=1, key="form_duration_sec_rem")

        duration_sec = max(int(dur_min) * 60 + int(dur_sec_rem), 1)

        t1, t2 = st.columns([1.3, 1.0])
        with t1:
            publish_hour = st.slider(
                "Giờ đăng dự kiến (giờ VN UTC+7)",
                min_value=0,
                max_value=23,
                key="form_publish_hour",
                help="Khung giờ vàng phổ biến tại Việt Nam: 18:00 - 21:00",
            )
        with t2:
            weekday_labels = [lbl for _, lbl in WEEKDAY_OPTIONS]
            weekday_idx = st.selectbox(
                "Thứ phát hành",
                options=list(range(7)),
                format_func=lambda i: weekday_labels[i],
                key="form_publish_dayofweek",
            )

        st.markdown(
            f'<div class="section-heading" style="margin-top:0.85rem;">{ICONS["activity"]} 2. Quy mô kênh YouTube</div>',
            unsafe_allow_html=True,
        )
        ch1, ch2 = st.columns(2)
        with ch1:
            channel_subscribers = st.number_input(
                "Số người đăng ký (Subscribers)", min_value=0, step=1000, key="form_channel_subscribers"
            )
            channel_video_count = st.number_input(
                "Tổng số video đã đăng", min_value=0, step=5, key="form_channel_video_count"
            )
        with ch2:
            channel_total_views = st.number_input(
                "Tổng lượt xem toàn kênh", min_value=0, step=50000, key="form_channel_total_views"
            )
            channel_age_days = st.number_input(
                "Tuổi kênh (số ngày)", min_value=0, max_value=10000, step=30, key="form_channel_age_days"
            )

        with st.expander("Cấu hình kỹ thuật & nâng cao", expanded=False):
            a1, a2, a3 = st.columns(3)
            with a1:
                definition = st.selectbox("Chất lượng", ["hd", "sd"], key="form_definition")
                channel_country = st.text_input("Quốc gia kênh", key="form_channel_country")
            with a2:
                default_language = st.text_input("Ngôn ngữ video", key="form_default_language")
                default_audio_language = st.text_input("Ngôn ngữ âm thanh", key="form_default_audio_language")
            with a3:
                caption = st.checkbox("Có phụ đề (CC)", key="form_caption")
                licensed_content = st.checkbox("Có bản quyền", key="form_licensed_content")
                made_for_kids = st.checkbox("Dành cho trẻ em", key="form_made_for_kids")
            # ui-ux-pro-max chart threshold: 4-12 bars optimal for readability
            top_k = st.slider("Số đặc trưng SHAP hiển thị (tối ưu 4–12)", min_value=4, max_value=12, value=10)

        submit = st.button(
            "Phân tích & Dự đoán Tiềm năng Viral",
            type="primary",
            width="stretch",
            disabled=not bool(title.strip()),
        )

        if submit:
            payload: dict[str, Any] = {
                "title": title.strip(),
                "description": description,
                "tags": tags_raw,
                "category_name": category_name,
                "duration_sec": duration_sec,
                "publish_hour": int(publish_hour),
                "publish_dayofweek": int(weekday_idx),
                "definition": definition,
                "dimension": "2d",
                "caption": bool(caption),
                "licensed_content": bool(licensed_content),
                "made_for_kids": bool(made_for_kids),
                "channel_subscribers": int(channel_subscribers),
                "channel_total_views": int(channel_total_views),
                "channel_video_count": int(channel_video_count),
                "channel_age_days": int(channel_age_days),
                "channel_country": (channel_country or "VN").strip().upper(),
                "default_language": (default_language or "vi").strip(),
                "default_audio_language": (default_audio_language or "").strip(),
                "top_k": int(top_k),
            }
            with st.spinner("Đang gọi FastAPI Backend (/predict) & tính Exact TreeSHAP..."):
                res, rt_ms, err = call_predict(api_url, payload)
            if err:
                st.error(err)
            else:
                st.session_state["last_result"] = res
                st.session_state["last_payload"] = payload
                st.session_state["last_roundtrip_ms"] = rt_ms

    # Right Column — Prediction Results, Filtered SHAP, Recommendations & HTTP Inspector
    with right_col:
        st.markdown(
            f'<div class="section-heading">{ICONS["bar_chart"]} 3. Kết quả dự đoán & giải thích TreeSHAP</div>',
            unsafe_allow_html=True,
        )
        res = st.session_state.get("last_result")
        rt_ms = st.session_state.get("last_roundtrip_ms")

        if res is None:
            st.markdown(
                f"""
                <div class="empty-state">
                    <div>{ICONS["empty_chart"]}</div>
                    <div class="empty-title">Sẵn sàng phân tích video trước khi đăng</div>
                    <p class="empty-desc">
                        Chọn một <strong>dữ liệu mẫu</strong> ở thanh phía trên hoặc điền siêu dữ liệu bên trái,
                        sau đó nhấn <strong>Phân tích &amp; Dự đoán Tiềm năng Viral</strong> để nhận xác suất,
                        biểu đồ TreeSHAP và gợi ý tối ưu từ FastAPI Backend.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            is_viral = res["prediction"] == 1
            prob_pct = res["probability"] * 100.0
            thr_pct = res["threshold"] * 100.0
            conf_pct = res["confidence"] * 100.0
            delta_pct = prob_pct - thr_pct

            card_cls = "verdict-viral" if is_viral else "verdict-normal"
            badge_cls = "badge-viral" if is_viral else "badge-normal"
            badge_icon = ICONS["trending_up"] if is_viral else ICONS["minus_circle"]
            badge_txt = "VIRAL HIT DỰ KIẾN" if is_viral else "VIDEO THƯỜNG (NORMAL)"
            bar_color = "#059669" if is_viral else "#D97706"
            delta_label = f"{delta_pct:+.1f}% so với ngưỡng ({thr_pct:.1f}%)"
            summary_line = (
                "Tín hiệu siêu dữ liệu vượt ngưỡng phân loại — video có tiềm năng bứt phá lượt xem."
                if is_viral
                else "Xác suất chưa đạt ngưỡng phân loại — xem các yếu tố kéo giảm ở biểu đồ SHAP bên dưới."
            )

            st.markdown(
                f"""
                <div class="verdict-card {card_cls}">
                    <div class="verdict-top">
                        <span class="verdict-badge {badge_cls}">{badge_icon} {badge_txt}</span>
                        <span class="delta-chip">{delta_label}</span>
                    </div>
                    <div class="prob-big">{prob_pct:.1f}%</div>
                    <div class="prob-summary">{summary_line}</div>
                    <div class="prob-bar-wrap" role="progressbar" aria-valuenow="{prob_pct:.1f}" aria-valuemin="0" aria-valuemax="100">
                        <div class="prob-bar-fill" style="width:{min(max(prob_pct, 2.0), 100.0):.1f}%; background:{bar_color};"></div>
                        <div class="prob-threshold-pin" style="left:{min(max(thr_pct, 1.0), 99.0):.1f}%;" title="Ngưỡng quyết định {thr_pct:.1f}%"></div>
                    </div>
                    <div class="prob-scale">
                        <span>0%</span>
                        <span>Ngưỡng: {thr_pct:.1f}%</span>
                        <span>100%</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-tile">
                        <div class="kpi-name">Xác suất Viral</div>
                        <div class="kpi-val">{prob_pct:.2f}%</div>
                    </div>
                    <div class="kpi-tile">
                        <div class="kpi-name">Độ tin cậy</div>
                        <div class="kpi-val">{conf_pct:.1f}%</div>
                    </div>
                    <div class="kpi-tile">
                        <div class="kpi-name">Mức tiềm năng</div>
                        <div class="kpi-val">{res["potential_tier"]}</div>
                    </div>
                    <div class="kpi-tile">
                        <div class="kpi-name">Độ trễ API</div>
                        <div class="kpi-val">{rt_ms:.0f} ms</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Filterable SHAP Contribution Chart (addresses Data-Dense Dashboard filter requirement)
            f_left, f_right = st.columns([1.4, 1.1])
            with f_left:
                st.markdown(
                    f'<div class="section-heading" style="margin-bottom:0.2rem;">{ICONS["bar_chart"]} Top đặc trưng đóng góp (Exact TreeSHAP)</div>',
                    unsafe_allow_html=True,
                )
            with f_right:
                direction_filter = st.radio(
                    "Lọc chiều tác động",
                    options=["Tất cả", "Tăng Viral (+)", "Giảm Viral (-)"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

            st.caption(
                f"Mô hình: **{res['model_name']}** · Base log-odds: `{res['base_value']:+.3f}` · "
                f"Server: `{res['latency_ms']:.1f} ms` · Tổng HTTP: `{rt_ms:.0f} ms` (SLA ≤ 10.000 ms)"
            )
            render_shap_chart(res["top_features"], direction_filter)

            with st.expander("Bảng chi tiết từng đặc trưng SHAP (A11y Fallback)", expanded=False):
                tbl = pd.DataFrame(res["top_features"])
                tbl["Tác động"] = tbl["direction"].map({"positive": "+ Tăng Viral", "negative": "- Giảm Viral"})
                tbl_view = tbl[["label_vi", "value_display", "contribution", "Tác động", "feature"]].rename(
                    columns={
                        "label_vi": "Đặc trưng",
                        "value_display": "Giá trị thực tế",
                        "contribution": "SHAP (log-odds)",
                        "feature": "Mã cột",
                    }
                )
                st.dataframe(tbl_view, width="stretch", hide_index=True)

            # Actionable recommendations with explicit text priority tags
            if res.get("recommendations"):
                st.markdown(
                    f'<div class="section-heading" style="margin-top:0.75rem;">{ICONS["bulb"]} Gợi ý tối ưu hóa trước khi đăng</div>',
                    unsafe_allow_html=True,
                )
                prio_label_map = {"high": "Ưu tiên cao", "medium": "Trung bình", "low": "Khuyến nghị"}
                for tip in res["recommendations"]:
                    prio = tip.get("priority", "medium")
                    prio_txt = prio_label_map.get(prio, "Trung bình")
                    st.markdown(
                        f"""
                        <div class="tip-card">
                            <div class="tip-head">
                                <span class="tip-title">{tip["title"]}</span>
                                <span class="prio-badge prio-{prio}">{prio_txt}</span>
                            </div>
                            <div class="tip-detail">{tip["detail"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with st.expander("Kiểm tra giao tiếp 2 Tầng (HTTP JSON Request / Response)", expanded=False):
                st.code(f"POST {api_url}/predict   (200 OK · {rt_ms:.0f} ms)", language="http")
                j1, j2 = st.columns(2)
                with j1:
                    st.caption("JSON Request (Frontend -> Backend)")
                    st.json(st.session_state.get("last_payload"))
                with j2:
                    st.caption("JSON Response (Backend -> Frontend)")
                    st.json(res)


if __name__ == "__main__":
    main()
