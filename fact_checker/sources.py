"""
Danh sách nguồn báo chí uy tín (Whitelist) và hàm đánh giá độ tin cậy nguồn.
Mức độ uy tín: 1.0 = cao nhất
"""

WHITELIST_NEWS = {
    # Báo chính phủ / nhà nước
    "baochinhphu.vn":      0.99,
    "chinhphu.vn":         0.99,
    "nhandan.vn":          0.98,
    "tapchicongsan.org.vn": 0.95,
    "cand.com.vn":         0.90,
    "baohaiquan.vn":       0.88,

    # Báo lớn đa nền tảng
    "vnexpress.net":       0.95,
    "vtv.vn":              0.95,
    "vov.vn":              0.95,
    "tuoitre.vn":          0.95,
    "thanhnien.vn":        0.92,
    "dantri.com.vn":       0.90,
    "sggp.org.vn":         0.90,
    "nld.com.vn":          0.88,
    "tienphong.vn":        0.88,
    "hanoimoi.vn":         0.88,
    "laodong.vn":          0.87,
    "hanoionline.vn":      0.85,
    "plo.vn":              0.83,
    "vietnamnet.vn":       0.88,

    # Báo chuyên ngành / địa phương
    "kinhtedothi.vn":      0.82,
    "congan.com.vn":       0.82,
    "zing.vn":             0.82,
    "anninhthudo.vn":      0.80,

    # Aggregator / bán tin tức
    "24h.com.vn":          0.75,
    "baomoi.com":          0.60,   # aggregator, không phải báo gốc

    # Bách khoa toàn thư — tốt cho sự thật nền tảng (thủ đô, ngày thành lập...)
    "vi.wikipedia.org":    0.90,
}

SOCIAL_MEDIA_DOMAINS = [
    "facebook.com", "fb.com",
    "tiktok.com",
    "youtube.com", "youtu.be",
    "twitter.com", "x.com",
    "instagram.com",
    "zalo.me",
]

UNKNOWN_PENALTY = 0.30

# ── Clickbait keywords — tín hiệu tin giả ─────────────────────────────────────
CLICKBAIT_KEYWORDS = [
    # Sensationalism
    "KINH HOÀNG", "SỐC", "ĐỘNG TRỜI", "CHẤN ĐỘNG", "KHỦNG KHIẾP",
    "KHÔNG THỂ TIN", "CỰC KỲ", "TUYỆT VỜI", "AI CŨNG PHẢI",
    # Viral call-to-action
    "HÃY CHIA SẺ", "SHARE NGAY", "LIKE VÀ SHARE", "BẤM LIKE",
    # Conspiracy framing
    "BÍ MẬT", "BỊ XÓA", "CHE GIẤU", "SỰ THẬT BỊ", "TIẾT LỘ",
    "ĐỘNG TRỜI", "TIẾT LỘ ĐỘNG TRỜI", "KHÔNG AI DÁM NÓI",
    # Health misinformation
    "100%", "ĐỘT PHÁ", "THẦN KỲ", "CHỮA BỆNH", "CHỮA KHỎI HOÀN TOÀN",
    "KHÔNG CẦN THUỐC", "BÍ QUYẾT DÂN GIAN",
    # Danger/fear
    "CẢNH BÁO KHẨN", "NGUY HIỂM CHẾT NGƯỜI", "TỬ VONG",
    # Lowercase variants
    "bị xóa", "che giấu", "sự thật bị", "tiết lộ động trời",
    "kinh hoàng", "sốc nặng", "không thể tin được", "chữa khỏi",
]

# Mỗi keyword tìm thấy → penalty 0.07, tối đa 0.30
CLICKBAIT_PENALTY_PER_KW = 0.07
CLICKBAIT_MAX_PENALTY    = 0.30


def detect_clickbait(text: str) -> tuple:
    """
    Phát hiện clickbait keywords trong claim.
    Trả về (penalty, matched_keywords).
    penalty: 0.0 → 0.30, nhân vào fact_score để giảm độ tin cậy.
    """
    text_upper = text.upper()
    matched = [kw for kw in CLICKBAIT_KEYWORDS if kw.upper() in text_upper]
    matched = list(dict.fromkeys(matched))   # dedup giữ thứ tự
    penalty = min(CLICKBAIT_MAX_PENALTY, len(matched) * CLICKBAIT_PENALTY_PER_KW)
    return round(penalty, 4), matched


def get_source_score(url: str) -> tuple:
    """
    Trả về (score, source_type).
    source_type: 'whitelist' | 'social' | 'unknown'
    """
    if not url:
        return UNKNOWN_PENALTY, "unknown"

    url_lower = url.lower().strip()
    if "://" in url_lower:
        url_lower = url_lower.split("://", 1)[1]
    url_lower = url_lower.lstrip("www.")

    for domain, score in WHITELIST_NEWS.items():
        if domain in url_lower:
            return score, "whitelist"

    for domain in SOCIAL_MEDIA_DOMAINS:
        if domain in url_lower:
            return 0.40, "social"

    return UNKNOWN_PENALTY, "unknown"
