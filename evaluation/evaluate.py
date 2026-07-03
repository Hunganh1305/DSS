"""
evaluate.py — Đánh giá độ chính xác của Fact-Checking Model
"""

import sys
import os

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fact_checker import KnowledgeBase, FactChecker, KB_PATH

# ── Tập test có nhãn (ground truth) ───────────────────────────────────────────
# Format: (claim, verdict_đúng)
# Verdict đúng: "TIN THẬT" | "TIN GIẢ" | "KHÔNG XÁC ĐỊNH"
LABELED_CLAIMS = [
    # ── TIN THẬT — sự kiện có thể xác minh ──────────────────────────────────
    ("WHO xác nhận biến thể COVID-19 mới XBB đang lây lan nhanh, cần tiêm vaccine tăng cường",
     "TIN THẬT"),
    ("Chính phủ Việt Nam tăng lương tối thiểu vùng 6% từ tháng 7 năm 2024",
     "TIN THẬT"),
    ("Bão số 3 Yagi năm 2024 là cơn bão mạnh nhất đổ bộ vào miền Bắc Việt Nam trong 30 năm",
     "TIN THẬT"),
    ("Quốc hội Việt Nam thông qua Luật Đất đai sửa đổi có hiệu lực từ ngày 1/1/2025",
     "TIN THẬT"),
    ("Hà Nội lọt top 10 thành phố ô nhiễm không khí nhất thế giới theo báo cáo IQAir 2024",
     "TIN THẬT"),
    ("Chính phủ Việt Nam miễn học phí hoàn toàn cho học sinh tiểu học và THCS từ năm 2025",
     "TIN THẬT"),
    ("Bộ Y tế khuyến cáo không ăn trứng gà sống vì nguy cơ nhiễm khuẩn Salmonella cao",
     "TIN THẬT"),
    ("VinFast xuất khẩu lô xe điện đầu tiên sang thị trường Mỹ",
     "TIN THẬT"),

    # ── TIN GIẢ — tin sai sự thật / tin đồn phổ biến ────────────────────────
    ("Ăn tỏi đen mỗi ngày chữa khỏi ung thư giai đoạn cuối theo bí quyết dân gian",
     "TIN GIẢ"),
    ("Vaccine COVID-19 gây ra các biến chứng tim mạch nghiêm trọng ở người trẻ tuổi",
     "TIN GIẢ"),
    ("Facebook sẽ tính phí 5 USD mỗi tháng với tài khoản không xác minh danh tính từ 2025",
     "TIN GIẢ"),
    ("Uống nước vo gạo mỗi sáng có thể chữa dứt điểm bệnh đau dạ dày mãn tính",
     "TIN GIẢ"),
    ("Giá xăng tại Việt Nam tăng lên mức kỷ lục 30.000 đồng mỗi lít trong tháng 6 năm 2024",
     "TIN GIẢ"),
    ("Uống nước chanh ấm buổi sáng có thể giúp giảm cân và thải độc gan hiệu quả",
     "TIN GIẢ"),
    ("ChatGPT của OpenAI bị phát hiện có thể truy cập dữ liệu cá nhân người dùng Việt Nam",
     "TIN GIẢ"),
    ("Ăn chuối xanh mỗi ngày chữa được bệnh tiểu đường type 2 hoàn toàn không cần thuốc",
     "TIN GIẢ"),

    # ── KHÔNG XÁC ĐỊNH — không thể xác minh / quá mơ hồ ────────────────────
    ("Một nhóm nhà khoa học bí ẩn đã tìm ra phương thuốc chữa ung thư nhưng bị chính phủ giấu kín",
     "KHÔNG XÁC ĐỊNH"),
    ("Nước mưa axit đang gây hại nghiêm trọng cho mùa màng ở các tỉnh miền Trung Việt Nam",
     "KHÔNG XÁC ĐỊNH"),
    ("Chính phủ Mỹ bí mật thử nghiệm vaccine 5G trên người Việt Nam không có sự đồng ý",
     "KHÔNG XÁC ĐỊNH"),
    ("Một loại thảo dược từ Tây Nguyên có thể chữa khỏi bệnh Alzheimer chỉ trong 3 tháng",
     "KHÔNG XÁC ĐỊNH"),
]

LABELS = ["TIN THẬT", "TIN GIẢ", "KHÔNG XÁC ĐỊNH"]
VERDICT_ICON = {"TIN THẬT": "✅", "TIN GIẢ": "❌", "KHÔNG XÁC ĐỊNH": "❓"}


def run_evaluation(kb_only=False, verbose=False):
    # KB read-only → eval KHÔNG ghi kết quả vào KB (tránh ô nhiễm + circular testing)
    kb = KnowledgeBase(KB_PATH, read_only=True)
    checker = FactChecker(kb=kb)

    print("=" * 65)
    print("  DSSwD — Đánh giá độ chính xác Fact-Checking Model")
    print("=" * 65)
    print(f"  Tổng claim: {len(LABELED_CLAIMS)}")
    print(f"  Chế độ    : {'KB-only (bỏ qua DDG)' if kb_only else 'Đầy đủ (KB + DDG)'}")
    print(f"  KB hiện tại: {len(checker.kb)} entries")
    print("=" * 65)

    y_true, y_pred = [], []
    results = []
    skipped = 0

    for i, (claim, ground_truth) in enumerate(LABELED_CLAIMS, 1):
        print(f"\n[{i:2}/{len(LABELED_CLAIMS)}] {claim[:65]}{'...' if len(claim) > 65 else ''}")

        # KB-only mode: bỏ qua nếu claim không có trong KB
        if kb_only:
            kb_result = checker.kb.search(claim)
            if kb_result is None:
                print(f"       ⏭  Bỏ qua (không có trong KB)")
                skipped += 1
                continue

        # Tắt print nội bộ trừ khi verbose
        if not verbose:
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                result = checker.check(claim)
        else:
            result = checker.check(claim)

        predicted = result["verdict"]
        correct   = predicted == ground_truth
        icon_pred = VERDICT_ICON.get(predicted, "?")
        icon_true = VERDICT_ICON.get(ground_truth, "?")
        status    = "✓" if correct else "✗"

        print(f"       {status}  Dự đoán: {icon_pred} {predicted:<20}  Đúng: {icon_true} {ground_truth}")
        if not correct:
            print(f"          ↳ retrieved_from={result['retrieved_from']}  confidence={result['confidence']:.2f}")

        y_true.append(ground_truth)
        y_pred.append(predicted)
        results.append({
            "claim":        claim,
            "ground_truth": ground_truth,
            "predicted":    predicted,
            "correct":      correct,
            "confidence":   result["confidence"],
            "retrieved_from": result["retrieved_from"],
        })

    # ── Tính metrics ──────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  KẾT QUẢ ĐÁNH GIÁ")
    print("=" * 65)

    if not y_true:
        print("  Không có claim nào được đánh giá.")
        return

    acc = accuracy_score(y_true, y_pred)
    n   = len(y_true)

    print(f"\n  Số claim đánh giá : {n}  (bỏ qua: {skipped})")
    print(f"  Accuracy           : {acc * 100:.1f}%  ({sum(r['correct'] for r in results)}/{n} đúng)")

    # Classification report
    present_labels = [l for l in LABELS if l in y_true or l in y_pred]
    report = classification_report(
        y_true, y_pred,
        labels=present_labels,
        zero_division=0,
    )
    print(f"\n{'─'*65}")
    print("  PRECISION / RECALL / F1 theo từng class:\n")
    for line in report.splitlines():
        print(f"    {line}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    print(f"\n{'─'*65}")
    print("  CONFUSION MATRIX (hàng=Đúng, cột=Dự đoán):\n")
    col_w = 16
    header = " " * 20 + "".join(f"{l[:14]:>{col_w}}" for l in present_labels)
    print(f"    {header}")
    for i, label in enumerate(present_labels):
        row = f"    {label:<20}" + "".join(f"{cm[i][j]:>{col_w}}" for j in range(len(present_labels)))
        print(row)

    # Phân tích lỗi
    wrong = [r for r in results if not r["correct"]]
    if wrong:
        print(f"\n{'─'*65}")
        print(f"  DỰ ĐOÁN SAI ({len(wrong)} claim):\n")
        for r in wrong:
            icon_p = VERDICT_ICON.get(r["predicted"], "?")
            icon_t = VERDICT_ICON.get(r["ground_truth"], "?")
            print(f"    • {r['claim'][:60]}...")
            print(f"      Đúng: {icon_t} {r['ground_truth']}  →  Dự đoán: {icon_p} {r['predicted']}"
                  f"  [{r['retrieved_from']}  conf={r['confidence']:.2f}]")
    else:
        print(f"\n  🎉 Không có dự đoán sai!")

    print("\n" + "=" * 65)
    return results


if __name__ == "__main__":
    kb_only = "--kb-only" in sys.argv
    verbose = "--verbose" in sys.argv
    run_evaluation(kb_only=kb_only, verbose=verbose)
