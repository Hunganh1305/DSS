# DSSwD — Fact-Checking Module

**Đề tài:** Đánh giá độ uy tín bài viết Facebook (Fake News Detection)  
**Trường:** UIT - ĐHQG TP.HCM | Môn: Hệ Hỗ trợ Ra Quyết định  
**GVHD:** TS. Lê Thanh Tùng

---

## 1. Vị trí trong hệ thống lớn

```
┌─────────────────────────────────────────────────────────┐
│                    Bài viết Facebook                    │
└──────────────────────────┬──────────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │    Trích xuất Claim     │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │  [Fact-Checking Module] │  ← module này
              │   fact_checker/         │
              └────────────┬────────────┘
                           │ fact_score (0.0 – 1.0)
                           │ verdict
                           │
              ┌────────────▼────────────┐
              │   Các tín hiệu khác     │
              │  (nguồn trang, likes…)  │
              └────────────┬────────────┘
                           │
              ┌────────────▼────────────┐
              │     Score_final         │
              │  = base×w1 + fact×w2    │
              └─────────────────────────┘
```

---

## 2. Pipeline fact-checking

```
[Claim đầu vào]
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│ Bước 0 — Clickbait Detection                           │
│  penalty = min(0.30, n_keywords × 0.07)                │
└──────────────────────────┬──────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│ Bước 1 — KB Lookup (TF-IDF bigram, threshold=0.55)     │
│  + bypass nếu claim chứa từ khoá thời gian            │
│  + bypass nếu KB entry mâu thuẫn hoặc khác chủ thể    │
└──────────┬──────────────────────────┬───────────────────┘
           │ KB HIT                   │ KB MISS / bypass
           │ Trả kết quả, DỪNG        ▼
           │               ┌────────────────────────────────┐
           │               │ Bước 2 — Wikipedia + DDG       │
           │               └──────────────┬─────────────────┘
           │                              │ 0 kết quả → NONE
           │                              ▼
           │               ┌──────────────────────────────┐
           │               │ Bước 3 — Evaluate            │
           │               │  so khớp mức câu             │
           │               │  combined = text_sim ×       │
           │               │   (0.60 + 0.40 × src_cred)  │
           │               │                              │
           │               │  contradiction → TIN GIẢ    │
           │               │  số liệu không xác nhận     │
           │               │    → KHÔNG XÁC ĐỊNH         │
           │               │  combined ≥ 0.35 → TIN THẬT │
           │               │  combined < 0.35 → KXĐ      │
           │               └──────────────┬───────────────┘
           │                              │
           │                              ▼
           │               ┌──────────────────────────────┐
           │               │ Bước 4 — Save to KB          │
           │               │  chỉ lưu TIN THẬT / TIN GIẢ │
           │               │  KHÔNG XÁC ĐỊNH → không lưu │
           │               └──────────────────────────────┘
           │
           └──────────────────────────────────────────────
```

---

## 3. Output của `FactChecker.check(claim)`

```python
{
    "claim":              "...",
    "verdict":            "TIN THẬT",     # TIN THẬT | TIN GIẢ | KHÔNG XÁC ĐỊNH
    "confidence":         0.82,
    "fact_score":         0.74,
    "retrieved_from":     "KB",           # KB | DDG | NONE
    "source_url":         "https://…",
    "source_title":       "...",
    "source_snippet":     "...",          # câu bằng chứng tốt nhất
    "text_sim":           0.61,           # độ khớp claim ↔ bằng chứng
    "kb_similarity":      0.72,           # sim score nếu lấy từ KB
    "source_credibility": 0.95,
    "source_type":        "whitelist",
    "clickbait_keywords": ["BÍ MẬT"],
    "clickbait_penalty":  0.07,
    "keywords":           ["kw1", …],
    "saved_to_kb":        False,
    "entry":              {…},
    "search_results":     […],
}
```

---

## 4. Verdicts & ý nghĩa

| Verdict | Điều kiện | Ý nghĩa |
|---|---|---|
| `TIN THẬT` | KB hit, hoặc DDG combined ≥ 0.35, không mâu thuẫn, số liệu được xác nhận | Có nguồn uy tín xác nhận |
| `TIN GIẢ` | Claim chứa chi tiết mâu thuẫn với nguồn uy tín | Nguồn nói khác → claim sai |
| `KHÔNG XÁC ĐỊNH` | combined < 0.35, không có nguồn, hoặc số liệu trong claim vắng mặt trong nguồn | Không đủ bằng chứng |

### 4.1 Phát hiện mâu thuẫn

TF-IDF chỉ đo độ trùng từ — không phân biệt được claim đổi/bịa chi tiết quan trọng.
Hệ thống dùng 5 lớp kiểm tra bổ sung:

**1. Qualifier + identifier** (`_find_contradictions`)  
TF-IDF bỏ qua token 1 ký tự. Regex bắt cặp `<qualifier> <chữ/số>` rồi so sánh identifier giữa claim và nguồn. Luôn chạy.

**2. Proper noun** (`_find_contradictions`)  
Phát hiện tên riêng trong claim không xuất hiện trong nguồn. Chỉ chạy khi `text_sim ≥ 0.30` — claim phải gần như paraphrase nguồn thì việc vắng tên riêng mới có nghĩa.

**3. Assertion mismatch** (`_find_contradictions`)  
Claim khẳng định kết quả dứt khoát (nhóm đồng nghĩa) nhưng bài nguồn tốt nhất không xác nhận nhóm đó. Chỉ chạy khi `text_sim ≥ 0.20`. Assertion chỉ tính là được xác nhận khi xuất hiện trong **chính bài nguồn tốt nhất** — không phải bài khác trong cùng kết quả tìm kiếm.

**4. Khác chủ thể, cùng khẳng định** (`_subject_mismatch`, luồng KB)  
Claim và KB entry cùng khẳng định nhưng về chủ thể khác nhau → verdict của entry không áp dụng được → bypass KB, xác minh lại. Không phụ thuộc viết hoa.

**5. Số liệu không được xác nhận** (`_numeric_unverified`, luồng DDG)  
Claim chứa số cụ thể nhưng bài nguồn tốt nhất không đề cập số đó ở bất kỳ đâu → trùng chủ thể nhưng không xác nhận được số liệu → hạ xuống KHÔNG XÁC ĐỊNH.

---

## 5. Công thức fact_score

**Luồng KB:**
```
fact_score = kb_similarity × (1 - clickbait_penalty)
```

**Luồng DDG:**
```
text_sim   = max sentence-level cosine(claim, câu_trong_nguồn)
combined   = text_sim × (0.60 + 0.40 × source_credibility)
fact_score = combined × (1 - clickbait_penalty)
```

> So khớp mức **câu** (`_match_evidence`): tránh cosine bị loãng do snippet dài, đồng thời trả về đúng câu làm bằng chứng.

Nguồn uy tín **khuếch đại** text_sim thay vì tạo điểm sàn — tránh false TIN THẬT khi chỉ trùng chủ đề mà không xác nhận claim.

---

## 6. Nguồn tin cậy (Whitelist)

Tra **2 loại nguồn song song**, lấy kết quả khớp nhất:
- **Báo chí** (DuckDuckGo) — tin thời sự
- **Wikipedia tiếng Việt** (MediaWiki API) — sự thật nền tảng/bách khoa

| Nhóm | Domain | Điểm |
|---|---|---|
| Chính phủ | baochinhphu.vn, chinhphu.vn | 0.99 |
| Nhà nước | nhandan.vn, tapchicongsan.org.vn | 0.95–0.98 |
| Báo lớn | vnexpress.net, vtv.vn, vov.vn, tuoitre.vn | 0.95 |
| Báo chính thống | thanhnien.vn, dantri.com.vn, vietnamnet.vn | 0.88–0.92 |
| **Bách khoa** | **vi.wikipedia.org** | **0.90** |
| Báo địa phương | zing.vn, plo.vn, anninhthudo.vn | 0.80–0.83 |
| Aggregator | baomoi.com | 0.60 |

---

## 7. Clickbait Detection

```
penalty = min(0.30, n_keywords × 0.07)
```

Áp vào `fact_score` ở cả 2 luồng KB và DDG.

---

## 8. Knowledge Base

**File:** `data/kb/knowledge_base.json`

```json
{
    "id":         "news_<8 hex MD5>",
    "content":    "<nội dung claim>",
    "verdict":    "TIN THẬT | TIN GIẢ",
    "source":     "<URL>",
    "checked_at": "YYYY-MM-DD",
    "keywords":   ["kw1", "kw2"],
    "embedding":  [<float TF-IDF dims>]
}
```

- **Dedup:** `id = "news_" + md5(content)[:8]`
- **Self-learning:** claim có kết quả rõ ràng (TIN THẬT / TIN GIẢ) tự lưu vào KB
- **Không lưu KHÔNG XÁC ĐỊNH** — tránh ô nhiễm KB bằng phán đoán yếu
- **read_only=True** — dùng khi eval/test để không ghi KB

---

## 9. Constants chính

| Constant | Giá trị | Ý nghĩa |
|---|---|---|
| `SIM_THRESHOLD` | `0.55` | Ngưỡng cosine sim để KB hit |
| `SNIPPET_THRESHOLD_TRUE` | `0.35` | combined ≥ này → TIN THẬT |
| `CONTRADICTION_SIM_GATE` | `0.30` | text_sim tối thiểu để chạy proper-noun check |
| `ASSERTION_SIM_GATE` | `0.20` | text_sim tối thiểu để chạy assertion check |
| `SRC_BASE / SRC_SCALE` | `0.60 / 0.40` | Hệ số khuếch đại uy tín nguồn |
| `DDG_DELAY` | `1.0` s | Sleep giữa các lần gọi DDG (backoff 3 lần) |
| `MAX_DDG_RESULTS` | `5` | Số kết quả DDG tối đa |
| `MAX_KB_FEATURES` | `5000` | Max features TF-IDF khi search KB |
| `CLICKBAIT_PENALTY_PER_KW` | `0.07` | Penalty mỗi từ khoá clickbait |
| `CLICKBAIT_MAX_PENALTY` | `0.30` | Penalty tối đa |

---

## 10. Cấu trúc project

```
fact_checker_project/
│
├── README.md
├── main.py                  ← Entry point
├── bootstrap_kb.py          ← Nạp dataset vào KB (chạy 1 lần)
│
├── fact_checker/
│   ├── __init__.py
│   ├── core.py              ← KnowledgeBase + FactChecker (lõi chính)
│   └── sources.py           ← Whitelist, clickbait, credibility score
│
├── data/
│   ├── dataset/
│   │   └── news_dataset.csv ← Dataset gốc (4600+ rows)
│   └── kb/
│       └── knowledge_base.json ← KB đã build (4500+ entries)
│
├── evaluation/
│   ├── sample_test.py       ← Test nhanh: bảng kết quả, accuracy %
│   └── evaluate.py          ← Eval chi tiết: metrics, confusion matrix
│
├── tests/
│   └── test_fact_checker.py ← 15 unit tests (pytest)
│
├── pyproject.toml
├── setup.py
└── requirements.txt
```

---

## 11. Chạy nhanh

```bash
# Cài dependencies
pip install -r requirements.txt
pip install -e .

# Chạy ứng dụng (KB đã có sẵn, chạy được ngay)
python3 main.py
```

> **Nếu muốn build lại KB từ dataset:**
> ```bash
> python3 bootstrap_kb.py
> ```

### Đánh giá độ chính xác

**Bảng so sánh nhanh (20 sample)**
```bash
python3 evaluation/sample_test.py
```
**Output:** Bảng tóm tắt kết quả, accuracy %, phân loại sai (sai-an-toàn vs sai-nguy-hiểm)

**Metrics chi tiết (20 labeled claims)**
```bash
python3 evaluation/evaluate.py                 # Đầy đủ (KB + DDG)
python3 evaluation/evaluate.py --kb-only       # Chỉ claim có trong KB (nhanh)
python3 evaluation/evaluate.py --verbose       # In chi tiết từng claim
```
**Output:** Accuracy, Precision/Recall/F1 per class, Confusion Matrix, phân tích lỗi chi tiết

**Unit tests:**
```bash
python3 -m pytest tests/ -v
```

---

## 12. Tích hợp vào hệ thống lớn

```python
import fact_checker

checker = fact_checker.load()
result  = checker.check("nội dung claim")

fact_score = result["fact_score"]   # float [0.0, 1.0]
verdict    = result["verdict"]      # "TIN THẬT" | "TIN GIẢ" | "KHÔNG XÁC ĐỊNH"

Score_final = Score_base * w1 + fact_score * w2
```
