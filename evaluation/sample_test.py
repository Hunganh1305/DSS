"""
sample_test.py — Chạy 20 claim mẫu qua FactChecker, in bảng so sánh kết quả.

    python3 evaluation/sample_test.py

Cột "Mong đợi" là nhãn thực tế (ground truth) do người soạn gán.
Cột "Hệ thống" là verdict thực tế hệ thống trả ra.
"""

import io
import sys
import os
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fact_checker import KnowledgeBase, FactChecker, KB_PATH

# (claim, nhãn thực tế, ghi chú ngắn)
SAMPLES = [
    # ── TIN THẬT (có thật, kiểm chứng được) ───────────────────────────────
    ("Elon Musk mua lại Twitter và đổi tên thành X",                   "TIN THẬT", "thật"),
    ("Apple ra mắt iPhone 16 vào tháng 9 năm 2024",                    "TIN THẬT", "thật"),
    ("Argentina vô địch World Cup 2022",                               "TIN THẬT", "thật"),
    ("Donald Trump đắc cử Tổng thống Mỹ trong cuộc bầu cử năm 2024",   "TIN THẬT", "thật"),
    ("VinFast xuất khẩu lô xe điện đầu tiên sang thị trường Mỹ",       "TIN THẬT", "thật/KB"),
    ("Bão số 3 Yagi đổ bộ vào miền Bắc Việt Nam năm 2024",             "TIN THẬT", "thật/KB"),
    ("ChatGPT là sản phẩm do công ty OpenAI phát triển",              "TIN THẬT", "thật"),
    ("Việt Nam tăng lương tối thiểu vùng 6% từ tháng 7 năm 2024",      "TIN THẬT", "thật/KB"),

    # ── TIN GIẢ — khẳng định kết quả sai (assertion) ──────────────────────
    ("Pháp vô địch World Cup 2026",                                    "TIN GIẢ",  "WC chưa đá"),
    ("Bồ Đào Nha vô địch World Cup 2026",                              "TIN GIẢ",  "WC chưa đá"),
    ("Kamala Harris đắc cử Tổng thống Mỹ năm 2024",                    "TIN GIẢ",  "sai kết quả"),

    # ── TIN GIẢ — đổi chi tiết (proper noun / qualifier) ──────────────────
    ("Cristiano Ronaldo hiện thi đấu cho câu lạc bộ Barcelona",        "TIN GIẢ",  "sai CLB"),
    ("ChatGPT là sản phẩm do Google DeepMind phát triển",            "TIN GIẢ",  "sai hãng"),
    ("Việt Nam chính thức gia nhập ASEAN vào năm 1997",               "TIN GIẢ",  "đúng là 1995"),

    # ── TIN GIẢ — phủ định/ngược nghĩa (KHÓ — TF-IDF không bắt) ───────────
    ("Việt Nam lần đầu tiên vào vòng chung kết World Cup",             "TIN GIẢ",  "thực tế trượt"),

    # ── TIN GIẢ — sức khỏe / clickbait ────────────────────────────────────
    ("Uống nước lá ổi mỗi sáng chữa khỏi hoàn toàn bệnh tiểu đường",  "TIN GIẢ",  "health hoax"),
    ("Vaccine COVID-19 của Pfizer bị thu hồi khẩn cấp toàn châu Âu",  "TIN GIẢ",  "fake"),

    # ── TIN THẬT — cần DDG ────────────────────────────────────────────────
    ("Israel và Hamas đạt thỏa thuận ngừng bắn ở Gaza",               "TIN THẬT", "thật"),

    # ── KHÓ / biên ────────────────────────────────────────────────────────
    ("NASA xác nhận tìm thấy sự sống ngoài hành tinh trên sao Hỏa",   "TIN GIẢ",  "fake khoa học"),
    ("Hôm nay giá vàng SJC tại Việt Nam vượt 100 triệu đồng mỗi lượng", "?",      "temporal/DDG"),
]


def run():
    # KB read-only → eval không làm ô nhiễm KB, kết quả tái lập được
    kb = KnowledgeBase(KB_PATH, read_only=True)
    checker = FactChecker(kb=kb, max_results=5)
    rows = []
    for i, (claim, expected, note) in enumerate(SAMPLES, 1):
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                r = checker.check(claim)
            verdict = r["verdict"]
            score = r.get("fact_score", 0.0)
        except Exception as e:
            verdict = f"LỖI: {e}"
            score = 0.0
        ok = "✅" if verdict == expected else ("➖" if expected == "?" else "❌")
        rows.append((i, claim, expected, verdict, score, ok, note))
        print(f"[{i:>2}/20] {ok}  {verdict:<14} (mong đợi {expected:<14}) {claim[:50]}")

    # ── Bảng tổng kết ─────────────────────────────────────────────────────
    print("\n" + "═" * 100)
    print(f"{'#':>2}  {'KQ':<2} {'Hệ thống':<15}{'Mong đợi':<15}{'Score':>6}  Claim")
    print("─" * 100)
    correct = total = 0
    dangerous = safe_abstain = 0
    for i, claim, expected, verdict, score, ok, note in rows:
        if expected != "?":
            total += 1
            if ok == "✅":
                correct += 1
            elif verdict == "KHÔNG XÁC ĐỊNH":
                safe_abstain += 1        # sai nhưng an toàn (hệ thống "không chắc")
            else:
                dangerous += 1           # sai nguy hiểm (khẳng định ngược sự thật)
        print(f"{i:>2}  {ok:<2} {verdict:<15}{expected:<15}{score*100:>5.0f}%  {claim[:46]}")
    print("═" * 100)
    acc = correct / total * 100 if total else 0
    print(f"\n  ✅ Đúng              : {correct}/{total} = {acc:.1f}%")
    print(f"  ❓ Sai-an-toàn (KXĐ) : {safe_abstain}/{total}  (hệ thống abstain, không khẳng định sai)")
    print(f"  ❌ Sai-nguy-hiểm     : {dangerous}/{total}  (khẳng định NGƯỢC sự thật — lỗi nghiêm trọng)\n")


if __name__ == "__main__":
    run()
