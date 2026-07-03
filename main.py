"""
main.py — Entry point chính của hệ thống DSSwD Fact-Checking
──────────────────────────────────────────────────────────────
Chạy: python3 main.py
"""

from fact_checker import KnowledgeBase, FactChecker, KB_PATH

BANNER = """
╔══════════════════════════════════════════════════════╗
║   DSSwD — Hệ Hỗ trợ Ra Quyết định                    ║
║   Module: Kiểm chứng Sự thật (Fact-Checking)         ║
╚══════════════════════════════════════════════════════╝
"""

# ── Claim mẫu dạng Facebook post (không có tiêu đề) ────────────────────────
SAMPLE_CLAIMS = [
    "WHO xác nhận biến thể COVID-19 mới XBB đang lây lan nhanh, cần tiêm vaccine tăng cường",
    "Chính phủ Việt Nam tăng lương tối thiểu vùng 6% từ tháng 7 năm 2024",
    "Ăn tỏi đen mỗi ngày chữa khỏi ung thư giai đoạn cuối theo bí quyết dân gian",
    "Uống nước chanh ấm buổi sáng có thể giúp giảm cân và thải độc gan hiệu quả",
    "Vaccine COVID-19 gây ra các biến chứng tim mạch nghiêm trọng ở người trẻ tuổi",
    "Ngân hàng Nhà nước Việt Nam tăng lãi suất cơ bản lên 6% trong quý 2 năm 2024",
    "ChatGPT của OpenAI bị phát hiện có thể truy cập dữ liệu cá nhân người dùng Việt Nam",
    "Hà Nội lọt top 10 thành phố ô nhiễm không khí nhất thế giới theo báo cáo IQAir 2024",
    "Uống nước vo gạo mỗi sáng có thể chữa dứt điểm bệnh đau dạ dày mãn tính",
    "Facebook sẽ tính phí 5 USD mỗi tháng với tài khoản không xác minh danh tính từ 2025",
]

# ── Bài báo mẫu (có tiêu đề + nội dung) ────────────────────────────────────
SAMPLE_ARTICLES = [
    {
        "title": "Bão số 3 Yagi năm 2024 là cơn bão mạnh nhất đổ bộ vào miền Bắc Việt Nam trong 30 năm",
        "content": "Theo Trung tâm Dự báo Khí tượng Thủy văn Quốc gia, bão Yagi đổ bộ vào Quảng Ninh "
                   "với sức gió cấp 14, giật cấp 17, là cơn bão mạnh nhất miền Bắc kể từ năm 1994.",
    },
    {
        "title": "Quốc hội Việt Nam thông qua Luật Đất đai sửa đổi có hiệu lực từ ngày 1/1/2025",
        "content": "Sáng 18/1/2024, với 432/477 đại biểu tán thành, Quốc hội đã biểu quyết thông qua "
                   "Luật Đất đai (sửa đổi). Luật có hiệu lực thi hành từ ngày 1 tháng 1 năm 2025.",
    },
    {
        "title": "Chính phủ Việt Nam miễn học phí hoàn toàn cho học sinh tiểu học và THCS từ năm 2025",
        "content": "Bộ GD&ĐT cho biết từ năm học 2025-2026, học sinh các cấp tiểu học và THCS tại "
                   "trường công lập sẽ không còn phải đóng học phí theo chủ trương của Chính phủ.",
    },
    {
        "title": "VinFast xuất khẩu lô xe điện đầu tiên sang thị trường Mỹ",
        "content": "VinFast vừa xuất xưởng lô xe điện VF 8 đầu tiên để vận chuyển sang Mỹ. "
                   "Đây là bước tiến lớn của thương hiệu xe điện Việt Nam trên thị trường quốc tế.",
    },
    {
        "title": "Apple ra mắt kính thực tế hỗn hợp Vision Pro thế hệ 2 với giá 2.499 USD tại CES 2026",
        "content": "Apple được đồn đại sẽ giới thiệu phiên bản Vision Pro giá rẻ hơn vào năm 2026, "
                   "nhắm vào phân khúc người dùng phổ thông với mức giá khoảng 2.499 USD.",
    },
    {
        "title": "Indonesia chính thức gia nhập khối BRICS vào tháng 1 năm 2025",
        "content": "Indonesia đã trở thành thành viên chính thức của khối BRICS từ ngày 1/1/2025, "
                   "sau nhiều năm đàm phán. Đây là quốc gia Đông Nam Á đầu tiên gia nhập liên minh này.",
    },
]

_DDG_START_IDX = 9   # claim mẫu từ index này sẽ kích hoạt DDG


def _show_kb(kb: KnowledgeBase):
    print(f"\n📚 Knowledge Base: {len(kb)} entries")
    print("─" * 60)
    for i, e in enumerate(kb.entries, 1):
        icon = {"TIN THẬT": "🟢", "TIN GIẢ": "🔴", "KHÔNG XÁC ĐỊNH": "⚪"}.get(e["verdict"], "⚪")
        title_part = f"[{e['title'][:30]}...] " if e.get("title") else ""
        short = e["content"][:50] + "..." if len(e["content"]) > 50 else e["content"]
        print(f"  {i:>4}. {icon} {title_part}{short}")
        print(f"        {e['verdict']} | {e['checked_at']}")
    print("─" * 60)


def _run_check(checker: FactChecker, kb: KnowledgeBase, claim: str, title: str = ""):
    result = checker.check(claim, title=title)
    checker.format_result(result)
    if result.get("saved_to_kb"):
        print(f"\n  → KB đã cập nhật: {len(kb)} entries\n")


def _show_main_menu():
    print("\n" + "═" * 60)
    print("  Chọn chế độ kiểm chứng:")
    print("  [1]  Facebook post mẫu      (chỉ nội dung)")
    print("  [2]  Bài báo mẫu            (tiêu đề + nội dung)")
    print("  [3]  Tự nhập — Facebook post")
    print("  [4]  Tự nhập — Bài báo      (tiêu đề + nội dung)")
    print("  [kb] Xem Knowledge Base")
    print("  [q]  Thoát")
    print("═" * 60)


def _mode_sample_fb(checker: FactChecker, kb: KnowledgeBase):
    print("\n  📋 Facebook post mẫu:\n")
    for i, c in enumerate(SAMPLE_CLAIMS, 1):
        suffix = "  ← DDG" if i > _DDG_START_IDX else ""
        print(f"  [{i:>2}]{suffix}")
        print(f"       {c}")
    print(f"\n  (Claim [{_DDG_START_IDX + 1}–{len(SAMPLE_CLAIMS)}] sẽ tìm kiếm web)")

    raw = _prompt(f"\n  Nhập số (1–{len(SAMPLE_CLAIMS)}) hoặc Enter để quay lại: ")
    if not raw:
        return
    if not raw.isdigit() or not (1 <= int(raw) <= len(SAMPLE_CLAIMS)):
        print(f"  ⚠️  Vui lòng nhập số từ 1 đến {len(SAMPLE_CLAIMS)}.")
        return

    claim = SAMPLE_CLAIMS[int(raw) - 1]
    print(f"\n  → Nội dung:\n    \"{claim}\"")
    _run_check(checker, kb, claim)


def _mode_sample_article(checker: FactChecker, kb: KnowledgeBase):
    print("\n  📰 Bài báo mẫu:\n")
    for i, a in enumerate(SAMPLE_ARTICLES, 1):
        print(f"  [{i:>2}] {a['title']}")
    print()

    raw = _prompt(f"  Nhập số (1–{len(SAMPLE_ARTICLES)}) hoặc Enter để quay lại: ")
    if not raw:
        return
    if not raw.isdigit() or not (1 <= int(raw) <= len(SAMPLE_ARTICLES)):
        print(f"  ⚠️  Vui lòng nhập số từ 1 đến {len(SAMPLE_ARTICLES)}.")
        return

    article = SAMPLE_ARTICLES[int(raw) - 1]
    print(f"\n  → Tiêu đề : \"{article['title']}\"")
    print(f"  → Nội dung: \"{article['content'][:100]}...\"")
    _run_check(checker, kb, claim=article["content"], title=article["title"])


def _mode_custom_fb(checker: FactChecker, kb: KnowledgeBase):
    print("\n  Nhập nội dung Facebook post cần kiểm chứng (Enter để quay lại):")
    content = _prompt("  Nội dung > ")
    if not content:
        return
    _run_check(checker, kb, claim=content)


def _mode_custom_article(checker: FactChecker, kb: KnowledgeBase):
    print("\n  Nhập bài báo cần kiểm chứng (Enter để bỏ qua trường):")
    title = _prompt("  Tiêu đề  > ")
    if not title:
        print("  ℹ️  Không có tiêu đề — chuyển sang chế độ Facebook post.")

    content = _prompt("  Nội dung > ")
    if not content:
        return
    _run_check(checker, kb, claim=content, title=title)


def _prompt(msg: str) -> str:
    print(msg, end="")
    try:
        return input().strip()
    except (KeyboardInterrupt, EOFError):
        return ""


def main():
    print(BANNER)

    kb      = KnowledgeBase(KB_PATH)
    checker = FactChecker(kb=kb, max_results=7)
    print(f"  ✅ Knowledge Base đã tải: {len(kb)} entries")

    _DISPATCH = {
        "1":  lambda: _mode_sample_fb(checker, kb),
        "2":  lambda: _mode_sample_article(checker, kb),
        "3":  lambda: _mode_custom_fb(checker, kb),
        "4":  lambda: _mode_custom_article(checker, kb),
        "kb": lambda: _show_kb(kb),
    }

    while True:
        _show_main_menu()
        choice = _prompt("  Lựa chọn của bạn: ").lower()

        if choice == "q":
            print("  👋 Thoát.")
            break
        elif choice in _DISPATCH:
            _DISPATCH[choice]()
        else:
            print("  ⚠️  Vui lòng chọn 1, 2, 3, 4, kb hoặc q.")


if __name__ == "__main__":
    main()
