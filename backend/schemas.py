"""Pydantic v2 request and response schemas for the Viral Content Intelligence API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CATEGORY_ID_TO_NAME: dict[int, str] = {
    1: "Film & Animation",
    10: "Music",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
}

CATEGORY_NAME_TO_ID: dict[str, int] = {v: k for k, v in CATEGORY_ID_TO_NAME.items()}


class PredictRequest(BaseModel):
    """Normalized pre-publish YouTube video metadata payload."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "title": "Top 5 Bí Mật Đằng Sau Thuật Toán YouTube 2026 Mà Không Ai Nói Cho Bạn Biết!",
                "description": (
                    "Khám phá cơ chế đề xuất video của YouTube kèm hướng dẫn chi tiết từng bước.\n"
                    "00:00 Giới thiệu\n02:15 Chiến lược tiêu đề\n06:40 Tối ưu khung giờ đăng\n"
                    "#youtube #ai #sangtaonoidung https://example.com/guide"
                ),
                "tags": "youtube|thuat toan youtube|kiem tien youtube|sang tao noi dung|ai",
                "category_id": 28,
                "duration_sec": 745,
                "publish_hour": 19,
                "publish_dayofweek": 5,
                "definition": "hd",
                "caption": True,
                "channel_subscribers": 150000,
                "channel_total_views": 28000000,
                "channel_video_count": 180,
                "channel_age_days": 1460,
            }
        }
    )

    # Video content
    title: str = Field(..., min_length=1, max_length=300, description="Tiêu đề video dự kiến")
    description: str = Field(default="", max_length=15000, description="Nội dung mô tả video")
    tags: str | list[str] = Field(
        default="",
        description="Danh sách thẻ tags (chuỗi phân tách bằng '|' hoặc ',', hoặc mảng chuỗi)",
    )
    topic_categories: str = Field(default="", description="Chủ đề Wikipedia/YouTube (tùy chọn)")

    # Category (accept either category_name or category_id)
    category_name: str | None = Field(
        default=None,
        description="Tên danh mục YouTube (vd: 'Science & Technology', 'Gaming', 'Music')",
    )
    category_id: int | None = Field(
        default=None,
        description="Mã danh mục YouTube API (vd: 28 = Science & Technology, 20 = Gaming)",
    )

    # Schedule & technical settings
    duration_sec: int = Field(..., ge=1, le=86400, description="Thời lượng video (giây)")
    published_at: str | None = Field(
        default=None,
        description="Thời điểm đăng chuẩn ISO-8601 (nếu bỏ trống sẽ suy từ publish_hour & publish_dayofweek)",
    )
    publish_hour: int | None = Field(
        default=19, ge=0, le=23, description="Giờ đăng theo múi giờ Việt Nam (UTC+7, 0–23)"
    )
    publish_dayofweek: int | None = Field(
        default=5, ge=0, le=6, description="Thứ trong tuần theo giờ VN (0=Thứ 2 ... 6=Chủ nhật)"
    )
    dimension: Literal["2d", "3d"] = Field(default="2d", description="Định dạng khung hình (2d/3d)")
    definition: Literal["hd", "sd"] = Field(default="hd", description="Độ phân giải (hd/sd)")
    caption: bool = Field(default=False, description="Video có phụ đề (CC) hay không")
    licensed_content: bool = Field(default=True, description="Nội dung có bản quyền (licensedContent)")
    made_for_kids: bool = Field(default=False, description="Video dành riêng cho trẻ em")

    # Channel context
    channel_subscribers: int = Field(..., ge=0, description="Số người đăng ký của kênh")
    channel_total_views: int = Field(..., ge=0, description="Tổng lượt xem tích lũy của kênh")
    channel_video_count: int = Field(..., ge=0, description="Tổng số video đã đăng trên kênh")
    channel_published_at: str | None = Field(
        default=None,
        description="Ngày thành lập kênh ISO-8601 (tùy chọn, thay thế cho channel_age_days)",
    )
    channel_age_days: int | None = Field(
        default=1095, ge=0, le=10000, description="Tuổi kênh tính bằng ngày"
    )
    channel_country: str = Field(default="VN", min_length=2, max_length=10, description="Mã quốc gia kênh")
    default_language: str = Field(default="vi", max_length=16, description="Ngôn ngữ mặc định của video")
    default_audio_language: str = Field(
        default="vi", max_length=16, description="Ngôn ngữ âm thanh chính của video"
    )

    # Optional pre-publish channel history features (for future re-tuned models using HIST_COLS)
    h_logdur_med: float | None = Field(default=None, description="Trung vị log(1+duration) các video trước")
    h_logdur_dev: float | None = Field(default=None, description="Độ lệch log(1+duration) so với trung vị kênh")
    h_gap_days: float | None = Field(default=None, ge=0, description="Số ngày từ video trước của kênh")
    h_gap_med: float | None = Field(default=None, ge=0, description="Trung vị khoảng cách ngày đăng của kênh")
    h_gap_ratio: float | None = Field(default=None, ge=0, description="Tỷ lệ h_gap_days / h_gap_med")

    # Explanation control
    top_k: int = Field(default=10, ge=1, le=25, description="Số đặc trưng SHAP đóng góp lớn nhất trả về")

    @model_validator(mode="after")
    def resolve_category(self) -> "PredictRequest":
        if self.category_name:
            if self.category_name not in CATEGORY_NAME_TO_ID:
                valid = ", ".join(sorted(CATEGORY_NAME_TO_ID))
                raise ValueError(f"category_name '{self.category_name}' không hợp lệ. Giá trị hỗ trợ: {valid}")
            self.category_id = CATEGORY_NAME_TO_ID[self.category_name]
        elif self.category_id is not None:
            if self.category_id not in CATEGORY_ID_TO_NAME:
                valid_ids = ", ".join(str(k) for k in sorted(CATEGORY_ID_TO_NAME))
                raise ValueError(f"category_id {self.category_id} không hợp lệ. Mã hỗ trợ: {valid_ids}")
            self.category_name = CATEGORY_ID_TO_NAME[self.category_id]
        else:
            self.category_id = 28
            self.category_name = CATEGORY_ID_TO_NAME[28]
        return self


class FeatureContribution(BaseModel):
    """Single SHAP feature attribution item."""

    feature: str = Field(..., description="Tên đặc trưng kỹ thuật trong mô hình")
    label_vi: str = Field(..., description="Nhãn tiếng Việt dễ hiểu")
    value_display: str = Field(..., description="Giá trị thực tế của video ở đặc trưng này")
    contribution: float = Field(..., description="Giá trị đóng góp SHAP (log-odds)")
    direction: Literal["positive", "negative"] = Field(
        ..., description="positive = tăng khả năng Viral, negative = giảm khả năng Viral"
    )
    feature_group: Literal["content", "timing", "channel", "technical", "history", "keyword"]


class Recommendation(BaseModel):
    """Actionable pre-publish optimization suggestion."""

    title: str
    detail: str
    priority: Literal["high", "medium", "low"]


class PredictResponse(BaseModel):
    """Standardized prediction + SHAP explanation JSON response."""

    prediction: Literal[0, 1] = Field(..., description="1 = Viral Hit, 0 = Normal")
    label: Literal["Viral Hit", "Normal"]
    probability: float = Field(..., ge=0.0, le=1.0, description="Xác suất video đạt Viral Hit")
    viral_probability: float = Field(..., ge=0.0, le=1.0, description="Alias tương thích đặc tả README")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Độ tin cậy vào nhãn dự đoán")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Ngưỡng phân loại của mô hình")
    potential_tier: Literal["Rất cao", "Cao", "Trung bình", "Thấp"]
    base_value: float = Field(..., description="Giá trị cơ sở TreeSHAP (log-odds)")
    top_features: list[FeatureContribution]
    recommendations: list[Recommendation]
    latency_ms: float = Field(..., ge=0.0, description="Thời gian suy luận + SHAP trên server (ms)")
    model_name: str


class HealthResponse(BaseModel):
    """Server & model health check response."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str
    model_path: str
    threshold: float
    calibrator_loaded: bool
    uptime_sec: float
