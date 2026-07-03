"""
DSSwD Fact-Checking Module — Knowledge Base + Web Search
Đề tài: Đánh giá độ uy tín bài viết Facebook — UIT ĐHQG TP.HCM
"""

import json
import hashlib
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .sources import WHITELIST_NEWS, get_source_score, detect_clickbait

KB_PATH = str(Path(__file__).parent.parent / "data" / "kb" / "knowledge_base.json")
EMB_MODEL_NAME = "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base"
EMB_COVERAGE_MIN = 0.80   # dùng embedding search khi ≥80% entries có embedding
SIM_THRESHOLD = 0.55
KB_THRESHOLD  = SIM_THRESHOLD
DDG_DELAY = 1.0
MAX_DDG_RESULTS = 7
SNIPPET_THRESHOLD_TRUE = 0.35
MAX_KB_FEATURES = 5000

# Amplifies text_sim by source credibility rather than adding a floor — prevents
# topic-match fakes from reaching TIN THẬT via reputable source alone.
SRC_BASE  = 0.60
SRC_SCALE = 0.40

# Proper-noun check only fires when claim is nearly a paraphrase of the source.
# Low text_sim = different topic, not an altered detail — avoids false TIN GIẢ.
CONTRADICTION_SIM_GATE = 0.30
ASSERTION_SIM_GATE = 0.20

# Temporal claims must bypass KB and hit DDG for current data.
TEMPORAL_KEYWORDS = [
    "hôm nay", "hôm qua", "hôm kia",
    "tuần này", "tuần trước", "tuần tới",
    "tháng này", "tháng trước", "tháng tới",
    "năm nay", "năm ngoái", "vừa mới",
    "sáng nay", "chiều nay", "tối nay", "đêm nay",
]

WHITELIST = list(WHITELIST_NEWS.keys())
REQUIRED_ENTRY_KEYS = {"id", "content", "verdict", "source", "checked_at", "keywords", "embedding"}

# TF-IDF drops single-char tokens, so qualifier+identifier pairs need explicit regex.
QUALIFIER_WORDS = ["bảng", "vòng", "nhóm", "lô", "tổ", "khối", "hạng", "cụm", "lượt", "hiệp"]

# Vietnamese words capitalised by grammar (sentence-start), not proper nouns.
VIETNAMESE_CAPITALIZED_STOPWORDS = {
    "Tôi", "Ta", "Tao", "Mày", "Nó", "Họ", "Chúng", "Ai", "Mình", "Bạn",
    "Anh", "Chị", "Em", "Ông", "Bà", "Cô", "Chú", "Bác", "Cậu", "Người",
    "Và", "Hay", "Hoặc", "Nhưng", "Mà", "Còn", "Rồi", "Vì", "Do", "Bởi",
    "Nên", "Nếu", "Khi", "Lúc", "Tại", "Của", "Cho", "Từ", "Đến", "Với",
    "Theo", "Trong", "Trên", "Dưới", "Ngoài", "Giữa", "Sau", "Trước", "Về",
    "Hôm", "Sáng", "Chiều", "Tối", "Đêm", "Ngày", "Năm", "Tháng", "Tuần",
    "Này", "Đó", "Đấy", "Kia", "Đây", "Nay", "Vậy", "Thế",
    "Một", "Hai", "Ba", "Bốn", "Năm", "Các", "Những", "Mọi", "Mỗi", "Cả",
    "Có", "Không", "Đã", "Đang", "Sẽ", "Là", "Bị", "Được", "Vấn", "Vấn đề",
    "Vị", "Việc", "Sự", "Cái", "Con", "Chiếc", "Hơn", "Kém", "Khoảng",
}

ASSERTION_KEYWORD_GROUPS = [
    {"vô địch", "đăng quang", "nhà vô địch", "lên ngôi", "đoạt cúp", "giành chức vô địch"},
    {"đắc cử", "trúng cử", "thắng cử"},
    {"qua đời", "từ trần", "tạ thế", "thiệt mạng", "đột tử"},
    {"từ chức", "từ nhiệm", "bị cách chức", "bị phế truất"},
    {"bị bắt", "bị khởi tố", "bị truy tố", "bị bắt giữ"},
    {"phá sản", "vỡ nợ"},
    {"ly hôn", "ly dị"},
]

# Regex patterns for absolute medical cure claims — folk remedy + serious disease without
# a confirmed medical source is inherently implausible, so KXĐ → TIN GIẢ is warranted.
MEDICAL_ABSOLUTE_MARKERS = [
    r'chữa khỏi hoàn toàn',
    r'chữa khỏi.{0,20}giai đoạn cuối',
    r'chữa dứt điểm',
    r'chữa được.{0,10}hoàn toàn',
    r'không cần thuốc',
    r'bí quyết dân gian',
]
SERIOUS_CONDITIONS = [
    "ung thư", "tiểu đường", "dạ dày", "alzheimer", "ung bướu",
]

# Claims about extraordinary events (alien life, gov't conspiracy experiments) require
# very high evidence quality — low combined score must not yield TIN THẬT.
EXTRAORDINARY_CLAIM_PATTERNS = [
    r'sự sống (ngoài|trên) (hành tinh|sao)',
    r'chính phủ.{0,25}(giấu|che giấu).{0,10}(kín|bí)',
    r'bí mật thử nghiệm.{0,25}(vaccine|vũ khí|thuốc)',
]
HIGH_SUSPICION_THRESHOLD = 0.70
# Medical absolute claims need very strong source confirmation (wellness articles are insufficient).
MEDICAL_CLAIM_THRESHOLD = 0.65

# Function/domain words stripped before subject comparison to detect entity swaps
# without a named-entity whitelist or relying on capitalisation.
SUBJECT_STOPWORDS = {w.lower() for w in VIETNAMESE_CAPITALIZED_STOPWORDS} | {
    "là", "và", "các", "những", "của", "với", "cho", "từ", "đến", "sẽ", "đã",
    "đang", "một", "hai", "ba", "đội", "tuyển", "năm", "mùa", "giải", "world",
    "cup", "wc", "vòng", "bảng", "lượt", "trận", "tại", "ở", "trong", "sau",
    "trước", "khi", "thành", "trở", "nên", "sắp", "dự", "kiến",
}


def _extract_title_entities(title: str, top_k: int = 7) -> list:
    """Simple rule-based entity extraction từ tiêu đề bài báo.
    Ưu tiên: viết tắt (WHO, GDP) → danh từ riêng → số liệu quan trọng.
    Không cần NER model — reuse VIETNAMESE_CAPITALIZED_STOPWORDS đã có.
    """
    seen, entities = set(), []

    # 1. Viết tắt / từ tiếng Anh: WHO, COVID-19, GDP, AI
    for tok in re.findall(r'\b[A-Z][A-Z0-9\-]{1,}\b', title):
        if tok not in seen:
            entities.append(tok)
            seen.add(tok)

    # 2. Danh từ riêng: từ viết hoa không phải đầu câu, không phải stopword
    tokens = title.split()
    for i, raw in enumerate(tokens):
        tok = raw.strip('.,;:"\'()[]{}…')
        if (i > 0                                      # bỏ từ đầu câu
                and len(tok) >= 2
                and tok[0].isupper()
                and not tok.isupper()                  # all-caps đã xử lý ở trên
                and tok not in VIETNAMESE_CAPITALIZED_STOPWORDS
                and tok.lower() not in seen):
            entities.append(tok)
            seen.add(tok.lower())

    # 3. Số liệu nổi bật: năm, %, tiền tệ
    for m in re.finditer(
        r'\b(20\d{2}|19\d{2}|\d+[%]|\d+\s*(?:tỷ|triệu|nghìn|USD|VNĐ|đồng))\b', title
    ):
        val = m.group().strip()
        if val not in seen:
            entities.append(val)
            seen.add(val)

    return entities[:top_k]


# Module-level lazy encoder — loaded once, reused across all KnowledgeBase instances.
_enc_tokenizer = None
_enc_model = None

def _get_encoder():
    global _enc_tokenizer, _enc_model
    if _enc_model is None:
        import torch
        from transformers import AutoTokenizer, AutoModel
        print(f"⏳ Đang tải embedding model ({EMB_MODEL_NAME}) lần đầu...")
        _enc_tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL_NAME)
        _enc_model = AutoModel.from_pretrained(EMB_MODEL_NAME)
        _enc_model.eval()
        print("✅ Embedding model sẵn sàng.")
    return _enc_tokenizer, _enc_model


def _encode_query(text: str) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    tokenizer, model = _get_encoder()
    with torch.no_grad():
        enc = tokenizer(text, padding=True, truncation=True,
                        max_length=128, return_tensors="pt")
        out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        normed = F.normalize(pooled, p=2, dim=1)
    return normed.cpu().numpy()[0]


class KnowledgeBase:
    def __init__(self, path=KB_PATH, read_only=False):
        self.path = path
        self.read_only = read_only
        try:
            with open(path, encoding="utf-8") as f:
                self.entries = json.load(f)
        except FileNotFoundError:
            self.entries = []
        self._vectorizer = None
        self._tfidf_matrix = None
        self._emb_matrix = None   # (N, D) float32, None nếu coverage thấp
        self._index_size = 0

    def _rebuild_index(self):
        if not self.entries:
            self._vectorizer = None
            self._tfidf_matrix = None
            self._emb_matrix = None
            self._index_size = 0
            return

        corpus = [e["content"] for e in self.entries]

        # TF-IDF index (luôn xây)
        self._vectorizer = TfidfVectorizer(max_features=MAX_KB_FEATURES, ngram_range=(1, 2))
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

        # Embedding index — chỉ xây khi coverage đủ cao
        embs = [e.get("embedding") or [] for e in self.entries]
        valid = [(i, e) for i, e in enumerate(embs) if len(e) > 64]
        coverage = len(valid) / len(self.entries)
        if coverage >= EMB_COVERAGE_MIN and valid:
            dim = len(valid[0][1])
            matrix = np.zeros((len(self.entries), dim), dtype=np.float32)
            for idx, vec in valid:
                matrix[idx] = vec
            self._emb_matrix = matrix
            print(f"📐 Embedding index: {len(valid)}/{len(self.entries)} entries "
                  f"({coverage*100:.0f}%) dim={dim}")
        else:
            self._emb_matrix = None

        self._index_size = len(self.entries)

    def search(self, query, threshold=KB_THRESHOLD):
        if not self.entries:
            return None

        if self._vectorizer is None or self._index_size != len(self.entries):
            self._rebuild_index()

        # ── Semantic search (embedding) ──────────────────────────────────
        if self._emb_matrix is not None:
            try:
                q_emb = _encode_query(query)
                sims = cosine_similarity([q_emb], self._emb_matrix)[0]
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim >= threshold:
                    return {"entry": self.entries[best_idx], "similarity": round(best_sim, 4)}
                # Không hit → fallback TF-IDF
            except Exception as e:
                print(f"⚠️  Embedding search lỗi ({e}) — fallback TF-IDF")

        # ── TF-IDF fallback ───────────────────────────────────────────────
        query_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self._tfidf_matrix)[0]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= threshold:
            return {"entry": self.entries[best_idx], "similarity": round(best_sim, 4)}
        return None

    def add(self, content, verdict, source, keywords, title=""):
        entry_id = "news_" + hashlib.md5(content.encode("utf-8")).hexdigest()[:8]

        if any(e["id"] == entry_id for e in self.entries):
            return next(e for e in self.entries if e["id"] == entry_id)

        # Embed title+content combined để embedding phản ánh đầy đủ ngữ cảnh
        embed_text = (title + " " + content).strip() if title else content
        try:
            emb_vec = _encode_query(embed_text)
            embedding = [round(float(v), 5) for v in emb_vec]
        except Exception as e:
            print(f"⚠️  Không tạo được embedding cho entry mới ({e}) — lưu rỗng")
            embedding = []

        entry = {
            "id": entry_id,
            "title": title,
            "content": content,
            "verdict": verdict,
            "source": source,
            "checked_at": datetime.now().strftime("%Y-%m-%d"),
            "keywords": keywords,
            "embedding": embedding,
        }
        if self.read_only:
            print(f"📝 KB [read-only]: bỏ qua lưu [{entry_id}] verdict={verdict}")
            return entry
        self.entries.append(entry)
        self._save()
        print(f"✅ KB: Đã lưu [{entry_id}] verdict={verdict}")
        return entry

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)

    def __len__(self):
        return len(self.entries)


class FactChecker:
    def __init__(self, kb: KnowledgeBase, max_results=7):
        self.kb = kb
        self.max_results = max_results

    def extract_keywords(self, text, title="", top_k=5):
        if title:
            # Tiêu đề → entities (tác giả, tổ chức, sự kiện, số liệu)
            entities = _extract_title_entities(title, top_k=top_k)
            # Bổ sung từ nội dung nếu chưa đủ top_k
            if len(entities) < top_k:
                content_kws = self._tfidf_keywords(text, top_k=top_k)
                seen = {e.lower() for e in entities}
                for kw in content_kws:
                    if kw.lower() not in seen and len(entities) < top_k:
                        entities.append(kw)
                        seen.add(kw.lower())
            return entities
        return self._tfidf_keywords(text, top_k=top_k)

    def _tfidf_keywords(self, text, top_k=5):
        try:
            vectorizer = TfidfVectorizer(max_features=top_k * 3)
            vectorizer.fit([text])
            idf_scores = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))
            sorted_words = sorted(idf_scores.items(), key=lambda x: x[1], reverse=True)
            return [w for w, _ in sorted_words if not w.replace("/", "").isdigit()][:top_k]
        except Exception:
            words = [w for w in text.split() if not w.replace("/", "").isdigit()]
            return sorted(words, key=len, reverse=True)[:top_k]

    def search_trusted_sources(self, claim):
        TOP_SITES = [
            "vnexpress.net", "tuoitre.vn", "thanhnien.vn", "dantri.com.vn",
            "vtv.vn", "vov.vn", "nhandan.vn", "baochinhphu.vn",
        ]
        site_filter = " OR ".join(f"site:{s}" for s in TOP_SITES)
        query = claim + " " + site_filter

        results = []
        for attempt in range(1, 4):
            try:
                time.sleep(DDG_DELAY * attempt)
                try:
                    from ddgs import DDGS
                except ImportError:
                    from duckduckgo_search import DDGS
                with DDGS() as ddgs:
                    for r in ddgs.text(query, max_results=self.max_results * 3):
                        href = r.get("href", "")
                        domain = next((w for w in WHITELIST if w in href), None)
                        if domain:
                            results.append({
                                "title": r.get("title", ""),
                                "href": href,
                                "body": r.get("body", ""),
                                "source_domain": domain,
                            })
                        if len(results) >= self.max_results:
                            break
                break
            except Exception as e:
                if attempt < 3:
                    print(f"⚠️  DDG thử lần {attempt} thất bại ({e}) — thử lại...")
                else:
                    print(f"❌ Search lỗi sau {attempt} lần thử: {e}")
                    return []

        return results

    def search_wikipedia(self, claim, limit=3):
        """MediaWiki API — bổ sung nguồn bách khoa cho các sự thật nền tảng mà báo chí không viết tin."""
        api = "https://vi.wikipedia.org/w/api.php"
        params = {
            "action": "query", "format": "json",
            "generator": "search",
            "gsrsearch": claim, "gsrlimit": limit,
            "prop": "extracts",
            "exintro": 1, "explaintext": 1, "exsentences": 3,
        }
        url = api + "?" + urllib.parse.urlencode(params)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "DSSwD-FactChecker/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            return [
                {
                    "title": p.get("title", ""),
                    "href": "https://vi.wikipedia.org/wiki/" + urllib.parse.quote(
                        p.get("title", "").replace(" ", "_")
                    ),
                    "body": (p.get("extract") or "").strip(),
                    "source_domain": "vi.wikipedia.org",
                }
                for p in sorted(pages.values(), key=lambda p: p.get("index", 99))
                if (p.get("extract") or "").strip()
            ]
        except Exception as e:
            print(f"⚠️  Wikipedia lỗi: {e}")
            return []

    def evaluate_snippet(self, claim, snippet):
        # Unigram only: word-order variations between claim and headline destroy bigrams.
        if not snippet or not snippet.strip():
            return {"verdict": "TIN GIẢ", "confidence": 0.0}
        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 1))
            tfidf = vectorizer.fit_transform([claim, snippet])
            sim = float(cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0])
        except Exception:
            return {"verdict": "TIN GIẢ", "confidence": 0.0}
        verdict = "TIN THẬT" if sim >= SNIPPET_THRESHOLD_TRUE else "TIN GIẢ"
        return {"verdict": verdict, "confidence": round(sim, 4)}

    def _match_evidence(self, claim, title, body):
        """Trả về (best_sim, best_sentence) — so khớp mức câu để tránh dìm điểm do snippet dài."""
        text = (title + ". " + body).strip()
        sentences = re.split(r'(?<=[\.\?\!])\s+|\n+', text)
        candidates = [s.strip() for s in sentences if len(s.strip()) >= 8]
        if not candidates:
            candidates = [text]
        best_sim, best_sent = 0.0, candidates[0]
        for sent in candidates:
            sim = self.evaluate_snippet(claim, sent)["confidence"]
            if sim > best_sim:
                best_sim, best_sent = sim, sent
        return best_sim, best_sent

    def _is_temporal(self, claim: str) -> bool:
        return any(kw in claim.lower() for kw in TEMPORAL_KEYWORDS)

    def _find_contradictions(self, claim: str, reference: str,
                             check_qualifiers: bool = True,
                             check_proper_nouns: bool = True,
                             check_assertions: bool = True) -> list:
        contradictions = []
        seen = set()

        # 1. Qualifier + identifier
        if check_qualifiers:
            for q in QUALIFIER_WORDS:
                pat = rf'(?i:{q})\s+([A-Z]|\d+)\b'
                claim_idents = [m.lower() for m in re.findall(pat, claim)]
                if not claim_idents:
                    continue
                ref_idents = [m.lower() for m in re.findall(pat, reference)]
                if not ref_idents:
                    continue
                for ident in claim_idents:
                    key = f"{q}:{ident}"
                    if ident not in ref_idents and key not in seen:
                        seen.add(key)
                        contradictions.append(f"{q} {ident.upper()}")

        # 2. Proper noun mismatch
        if check_proper_nouns:
            ref_tokens = set(re.findall(r'[^\W\d_]+', reference.lower()))
            sentences = re.split(r'(?<=[\.\?\!])\s+', claim.strip())
            for sent in sentences:
                tokens = re.split(r'[\s,;:"\'()\[\]/\\]+', sent.strip())
                for idx, token in enumerate(tokens):
                    token = token.strip(".")
                    if len(token) < 2 or not token[0].isupper():
                        continue
                    if re.fullmatch(r'[\d%\.]+', token):
                        continue
                    # Abbreviations (THCS, WHO) and alphanumeric codes (COVID-19, G20)
                    # tokenize inconsistently between claim and source — too fragile to flag.
                    if token.isupper() or any(c.isdigit() for c in token):
                        continue
                    if idx == 0:  # sentence-initial capitalisation, not a proper noun
                        continue
                    if token in VIETNAMESE_CAPITALIZED_STOPWORDS:
                        continue
                    if token.lower() in seen:
                        continue
                    seen.add(token.lower())
                    if token.lower() not in ref_tokens:
                        contradictions.append(token)

        # 3. Assertion mismatch
        if check_assertions:
            claim_lower, ref_lower = claim.lower(), reference.lower()
            for group in ASSERTION_KEYWORD_GROUPS:
                in_claim = next((kw for kw in group if kw in claim_lower), None)
                if not in_claim:
                    continue
                if not any(kw in ref_lower for kw in group):
                    if in_claim not in seen:
                        seen.add(in_claim)
                        contradictions.append(in_claim)
        return contradictions

    def _assertion_mismatch(self, claim: str, reference: str) -> list:
        """Returns assertion groups where claim and reference disagree — prevents KB cache inheritance."""
        claim_lower, ref_lower = claim.lower(), reference.lower()
        return [
            next(iter(group))
            for group in ASSERTION_KEYWORD_GROUPS
            if any(kw in claim_lower for kw in group) != any(kw in ref_lower for kw in group)
        ]

    def _significant_tokens(self, text: str) -> set:
        """Token nội dung đặc trưng (bỏ số, từ chức năng/lĩnh vực) — không phụ thuộc viết hoa."""
        toks = re.findall(r'[^\W\d_]+', text, re.UNICODE)
        return {t for t in toks if len(t) >= 2 and t not in SUBJECT_STOPWORDS}

    def _numeric_unverified(self, claim: str, source_text: str) -> bool:
        """True when claim contains specific numbers absent from source — topic match ≠ quantitative confirmation."""
        claim_nums = set(re.findall(r'\b\d+\b', claim))
        if not claim_nums:
            return False
        source_nums = set(re.findall(r'\b\d+\b', source_text))
        return not claim_nums.intersection(source_nums)

    def _is_medical_absolute_claim(self, claim: str) -> bool:
        claim_l = claim.lower()
        return (
            any(re.search(p, claim_l) for p in MEDICAL_ABSOLUTE_MARKERS)
            and any(c in claim_l for c in SERIOUS_CONDITIONS)
        )

    def _is_extraordinary_claim(self, claim: str) -> bool:
        claim_l = claim.lower()
        return any(re.search(p, claim_l) for p in EXTRAORDINARY_CLAIM_PATTERNS)

    def _subject_mismatch(self, claim: str, reference: str) -> bool:
        """True khi claim và reference cùng khẳng định nhưng về chủ thể khác nhau.
        Không phụ thuộc viết hoa — hoạt động ngay cả khi người dùng gõ thường."""
        claim_l, ref_l = claim.lower(), reference.lower()
        shares_assertion = any(
            any(kw in claim_l for kw in g) and any(kw in ref_l for kw in g)
            for g in ASSERTION_KEYWORD_GROUPS
        )
        if not shares_assertion:
            return False
        for g in ASSERTION_KEYWORD_GROUPS:
            for kw in g:
                claim_l = claim_l.replace(kw, " ")
                ref_l = ref_l.replace(kw, " ")
        claim_only = self._significant_tokens(claim_l) - self._significant_tokens(ref_l)
        ref_only = self._significant_tokens(ref_l) - self._significant_tokens(claim_l)
        return bool(claim_only and ref_only)

    # ──────────────────────────────────────────────────────────────────
    # Helper methods cho pipeline mới
    # ──────────────────────────────────────────────────────────────────

    def _evaluate_web_results(self, claim: str, search_results: list, cb_penalty: float = 0.0):
        """Đánh giá claim dựa trên danh sách kết quả web.

        Returns:
            (verdict, fact_score, detail_dict)
        """
        if not search_results:
            return "KHÔNG XÁC ĐỊNH", 0.0, {}

        best_combined = best_text_sim = best_src_score = 0.0
        best_src_type = "unknown"
        best_result = None
        best_evidence = ""

        all_snippets = " ".join(
            (r.get("title", "") + " " + r.get("body", "")) for r in search_results
        )

        for r in search_results:
            text_sim, evidence = self._match_evidence(claim, r.get("title", ""), r.get("body", ""))
            r_src, r_type = get_source_score(r.get("href", ""))
            combined = text_sim * (SRC_BASE + SRC_SCALE * r_src)
            if combined > best_combined:
                best_combined, best_text_sim = combined, text_sim
                best_src_score, best_src_type = r_src, r_type
                best_result, best_evidence = r, evidence

        check_pn = best_text_sim >= CONTRADICTION_SIM_GATE
        check_as = best_text_sim >= ASSERTION_SIM_GATE
        contradictions = self._find_contradictions(
            claim, all_snippets, check_proper_nouns=check_pn, check_assertions=False
        )
        if best_result:
            best_ref = best_result.get("title", "") + " " + best_result.get("body", "")
            for c in self._find_contradictions(
                claim, best_ref, check_qualifiers=False,
                check_proper_nouns=check_pn, check_assertions=check_as,
            ):
                if c not in contradictions:
                    contradictions.append(c)

        source_url   = best_result["href"] if best_result else ""
        best_title   = best_result.get("title", "") if best_result else ""
        best_snippet = best_evidence or (best_result.get("body", "") if best_result else "")

        if contradictions:
            verdict    = "TIN GIẢ"
            fact_score = round((1 - best_text_sim) * 0.3 * (1 - cb_penalty), 4)
            print(f"  ⚠️  Web: mâu thuẫn {contradictions} → TIN GIẢ")
        else:
            verdict    = "TIN THẬT" if best_combined >= SNIPPET_THRESHOLD_TRUE else "KHÔNG XÁC ĐỊNH"
            fact_score = round(best_combined * (1 - cb_penalty), 4)
            if verdict == "TIN THẬT" and best_result:
                best_ref = best_result.get("title", "") + " " + best_result.get("body", "")
                if self._numeric_unverified(claim, best_ref):
                    print("  ⚠️  Web: số liệu claim không xuất hiện trong nguồn → KHÔNG XÁC ĐỊNH")
                    verdict    = "KHÔNG XÁC ĐỊNH"
                    fact_score = round(best_combined * 0.5 * (1 - cb_penalty), 4)

        if self._is_medical_absolute_claim(claim):
            if verdict in ("TIN THẬT", "KHÔNG XÁC ĐỊNH") and best_combined < MEDICAL_CLAIM_THRESHOLD:
                print("  ⚠️  Web: khẳng định tuyệt đối y tế, nguồn chưa đủ mạnh → TIN GIẢ")
                verdict    = "TIN GIẢ"
                fact_score = round((1 - best_combined) * 0.4 * (1 - cb_penalty), 4)

        if verdict == "TIN THẬT" and self._is_extraordinary_claim(claim):
            if best_combined < HIGH_SUSPICION_THRESHOLD:
                print(f"  ⚠️  Web: claim bất thường, combined={best_combined:.3f} → KHÔNG XÁC ĐỊNH")
                verdict    = "KHÔNG XÁC ĐỊNH"
                fact_score = round(best_combined * 0.5 * (1 - cb_penalty), 4)

        return verdict, fact_score, {
            "best_combined":  best_combined,
            "best_text_sim":  best_text_sim,
            "best_src_score": best_src_score,
            "best_src_type":  best_src_type,
            "source_url":     source_url,
            "source_title":   best_title,
            "source_snippet": best_snippet,
            "contradictions": contradictions,
            "search_results": search_results,
        }

    def _combine_verdicts(
        self,
        kb_result,
        kb_contradictions: list,
        web_verdict: str,
        web_score: float,
        cb_penalty: float,
    ):
        """Kết hợp KB + Web → (final_verdict, fact_score, verdict_source).

        Logic:
          - Mâu thuẫn với KB TIN THẬT → TIN GIẢ (web xác nhận hoặc không)
          - KB + Web đồng thuận       → boost confidence
          - KB ≠ Web (conflict)       → ưu tiên Web (current data), lower confidence
          - Chỉ KB hoặc chỉ Web       → dùng cái có, giảm nhẹ confidence
        """
        kb_entry   = kb_result["entry"] if kb_result else None
        kb_sim     = kb_result["similarity"] if kb_result else 0.0
        kb_verdict = kb_entry["verdict"] if kb_entry else None

        # ── Trường hợp mâu thuẫn với KB ─────────────────────────────────
        if kb_contradictions and kb_verdict == "TIN THẬT":
            # Sim thấp → match không chắc, contradiction có thể là false positive
            if kb_sim < 0.65:
                print(f"  ❓ KB mâu thuẫn nhưng sim yếu ({kb_sim:.3f}) → KHÔNG XÁC ĐỊNH")
                return "KHÔNG XÁC ĐỊNH", round(kb_sim * 0.3 * (1 - cb_penalty), 4), "KB_CONTRA"
            if web_verdict in ("TIN GIẢ", "TIN THẬT"):
                # Web có ý kiến → web + kb_contra đồng thuận rằng chi tiết sai
                score = round(web_score * (1 - cb_penalty), 4) if web_verdict == "TIN GIẢ" \
                    else round((1 - kb_sim) * 0.5 * (1 - cb_penalty), 4)
                print(f"  ❌ KB mâu thuẫn + Web={web_verdict} → TIN GIẢ")
                return "TIN GIẢ", score, "KB_CONTRA+WEB"
            else:
                score = round((1 - kb_sim) * 0.4 * (1 - cb_penalty), 4)
                print(f"  ❌ KB mâu thuẫn, Web không xác định → TIN GIẢ")
                return "TIN GIẢ", score, "KB_CONTRA"

        # ── KB và Web đều có verdict rõ ─────────────────────────────────
        if (kb_verdict and kb_verdict != "KHÔNG XÁC ĐỊNH"
                and web_verdict and web_verdict != "KHÔNG XÁC ĐỊNH"):
            if kb_verdict == web_verdict:
                boosted = round(min(max(kb_sim, web_score) * 1.1, 1.0) * (1 - cb_penalty), 4)
                print(f"  ✅ KB + Web đồng thuận: {kb_verdict} → boost score={boosted:.4f}")
                return kb_verdict, boosted, "KB+WEB"
            else:
                # Conflict: ưu tiên web (dữ liệu mới hơn), confidence giảm
                score = round(web_score * 0.8 * (1 - cb_penalty), 4)
                print(f"  ⚠️  Xung đột KB={kb_verdict} vs Web={web_verdict} → ưu tiên Web")
                return web_verdict, score, "WEB>KB"

        # ── Chỉ KB ──────────────────────────────────────────────────────
        if kb_verdict and kb_verdict != "KHÔNG XÁC ĐỊNH":
            # Sim thấp + không có web xác nhận → không đủ tin cậy để kết luận
            if kb_sim < 0.65:
                print(f"  ❓ KB: sim yếu ({kb_sim:.3f}), không có web → KHÔNG XÁC ĐỊNH")
                return "KHÔNG XÁC ĐỊNH", round(kb_sim * 0.5 * (1 - cb_penalty), 4), "KB"
            score = round(kb_sim * 0.9 * (1 - cb_penalty), 4)
            print(f"  ✅ Chỉ KB: {kb_verdict} sim={kb_sim:.3f}")
            return kb_verdict, score, "KB"

        # ── Chỉ Web ─────────────────────────────────────────────────────
        if web_verdict and web_verdict != "KHÔNG XÁC ĐỊNH":
            return web_verdict, round(web_score * (1 - cb_penalty), 4), "WEB"

        return "KHÔNG XÁC ĐỊNH", round(max(kb_sim, web_score) * (1 - cb_penalty), 4), "NONE"

    def _save_web_facts_to_kb(self, web_results: list, max_saves: int = 3):
        """Lưu web snippets chất lượng cao vào KB để KB ngày càng rộng hơn.

        Tiêu chí: nguồn trong whitelist, source_score ≥ 0.6, nội dung ≥ 30 ký tự.
        Giới hạn max_saves entry mới mỗi lần search để tránh spam KB.
        """
        saved = 0
        for r in web_results:
            if saved >= max_saves:
                break
            href   = r.get("href", "")
            title  = r.get("title", "").strip()
            body   = r.get("body", "").strip()
            if not title:
                continue
            src_score, _ = get_source_score(href)
            if src_score < 0.6:
                continue
            content = (title + ". " + body[:200]).strip() if body else title
            if len(content) < 30:
                continue
            kws = self.extract_keywords(content, top_k=5)
            self.kb.add(
                content=content,
                verdict="TIN THẬT",   # snippet từ nguồn uy tín = sự thật được báo cáo
                source=href,
                keywords=kws,
                title=title,
            )
            saved += 1
        if saved:
            print(f"  💾 KB grow: +{saved} entry từ web sources")

    # ──────────────────────────────────────────────────────────────────
    # Pipeline chính
    # ──────────────────────────────────────────────────────────────────

    def check(self, claim, title=""):
        """KB + Web luôn chạy đồng thời → cross-check → verdict → update KB.

        Args:
            claim: Nội dung bài viết / claim cần kiểm chứng.
            title: Tiêu đề bài báo (để trống nếu là Facebook post).
        """
        print(f"\n{'='*60}")
        if title:
            print(f"📰 Tiêu đề : {title[:75]}{'...' if len(title) > 75 else ''}")
        print(f"🔍 Kiểm tra: {claim[:80]}{'...' if len(claim) > 80 else ''}")
        print(f"{'='*60}")

        search_query = (title + " " + claim).strip() if title else claim

        cb_penalty, cb_keywords = detect_clickbait(search_query)
        if cb_keywords:
            print(f"⚠️  Clickbait: {cb_keywords} → penalty={cb_penalty:.2f}")

        keywords = self.extract_keywords(claim, title=title)

        # ── [1/3] KB Search ───────────────────────────────────────────────
        print("📊 [1/3] Tìm trong Knowledge Base...")
        if self._is_temporal(search_query):
            print("  ⏩ Bỏ qua KB — claim chứa từ khóa thời gian")
            kb_result = None
        else:
            kb_result = self.kb.search(search_query, threshold=KB_THRESHOLD)

        kb_contradictions = []
        if kb_result:
            entry_content = kb_result["entry"].get("content", "")
            if (self._assertion_mismatch(claim, entry_content)
                    or self._subject_mismatch(claim, entry_content)):
                print("  ⏩ KB entry không khớp chủ thể/khẳng định — bỏ qua")
                kb_result = None
            else:
                kb_contradictions = self._find_contradictions(claim, entry_content)
                if kb_contradictions:
                    print(f"  ⚠️  KB: mâu thuẫn chi tiết {kb_contradictions}")
                else:
                    print(f"  ✅ KB Hit sim={kb_result['similarity']:.4f} "
                          f"verdict={kb_result['entry']['verdict']}")

        # ── [2/3] Web Search — luôn chạy để cross-check ──────────────────
        print("🔍 [2/3] Wikipedia + DuckDuckGo (cross-check)...")
        wiki_results = self.search_wikipedia(search_query)
        ddg_results  = self.search_trusted_sources(search_query)
        web_results  = wiki_results + ddg_results
        print(f"  ✅ {len(web_results)} nguồn "
              f"({len(wiki_results)} Wikipedia + {len(ddg_results)} DDG)")

        web_verdict, web_score, web_detail = self._evaluate_web_results(
            claim, web_results, cb_penalty
        )
        print(f"  🌐 Web: {web_verdict} (score={web_score:.4f})")

        # ── [3/3] Cross-check KB × Web → verdict cuối ─────────────────────
        print("⚖️  [3/3] Cross-check → Kết luận...")
        final_verdict, fact_score, verdict_src = self._combine_verdicts(
            kb_result, kb_contradictions, web_verdict, web_score, cb_penalty
        )
        print(f"  📌 Final: {final_verdict} | score={fact_score:.4f} | via={verdict_src}")

        # ── Update KB ─────────────────────────────────────────────────────
        saved_entry = None
        if final_verdict != "KHÔNG XÁC ĐỊNH":
            saved_entry = self.kb.add(
                content=claim,
                verdict=final_verdict,
                source=web_detail.get("source_url", ""),
                keywords=keywords,
                title=title,
            )
            self._save_web_facts_to_kb(web_results)
        else:
            print("  ⚠️  Không đủ bằng chứng → KHÔNG XÁC ĐỊNH, không lưu KB")

        return {
            "claim":            claim,
            "input_title":      title,
            "verdict":          final_verdict,
            "verdict_source":   verdict_src,
            "fact_score":       fact_score,
            "confidence":       fact_score,
            # KB
            "kb_similarity":    kb_result["similarity"] if kb_result else None,
            "kb_entry":         kb_result["entry"] if kb_result else None,
            "kb_contradictions": kb_contradictions,
            # Web
            "retrieved_from":   verdict_src,
            "source_url":       web_detail.get("source_url", ""),
            "source_title":     web_detail.get("source_title", ""),
            "source_snippet":   web_detail.get("source_snippet", ""),
            "text_sim":         round(web_detail.get("best_text_sim", 0.0), 4),
            "source_credibility": web_detail.get("best_src_score", 0.0),
            "source_type":      web_detail.get("best_src_type", ""),
            "search_results":   web_results,
            "matched_sources":  web_results,
            # Misc
            "entry":            saved_entry,
            "saved_to_kb":      saved_entry is not None,
            "clickbait_keywords": cb_keywords,
            "clickbait_penalty":  cb_penalty,
            "keywords":         keywords,
        }

    def format_result(self, result):
        verdict_emoji = {"TIN THẬT": "✅", "TIN GIẢ": "❌", "KHÔNG XÁC ĐỊNH": "❓"}
        emoji  = verdict_emoji.get(result["verdict"], "❓")
        vsrc   = result.get("verdict_source", "")

        # Nhãn nguồn theo verdict_source
        src_label_map = {
            "KB+WEB":       "KB + Web (đồng thuận)",
            "WEB>KB":       "Web (ưu tiên, xung đột KB)",
            "KB_CONTRA":    "KB mâu thuẫn → TIN GIẢ",
            "KB_CONTRA+WEB":"KB mâu thuẫn + Web xác nhận",
            "KB":           "Knowledge Base",
            "WEB":          "Web (Wikipedia/DDG)",
            "NONE":         "Không đủ bằng chứng",
        }
        source_label = src_label_map.get(vsrc, vsrc or "?")

        # Nếu có URL web, thêm domain vào nhãn
        source_url = result.get("source_url", "")
        if source_url and vsrc in ("WEB", "WEB>KB", "KB+WEB"):
            if "wikipedia.org" in source_url:
                domain = "Wikipedia"
            else:
                domain = source_url.split("://", 1)[-1].split("/", 1)[0].lstrip("www.")
            source_label += f" · {domain}"

        input_title = (result.get("input_title") or "").strip()
        lines = ["─" * 60]
        if input_title:
            t = input_title[:80] + ("..." if len(input_title) > 80 else "")
            lines.append(f"📰  TIÊU ĐỀ     : {t}")
        lines += [
            f"{emoji}  KẾT QUẢ     : {result['verdict']}",
            f"🎯  FACT SCORE  : {result.get('fact_score', result['confidence']) * 100:.1f}%",
            f"📁  NGUỒN       : {source_label}",
        ]

        # KB info
        kb_sim = result.get("kb_similarity")
        if kb_sim is not None:
            lines.append(f"🗂️  KB tương đồng: {kb_sim * 100:.1f}%")
            kb_entry = result.get("kb_entry")
            if kb_entry:
                matched = kb_entry["content"][:80] + ("..." if len(kb_entry["content"]) > 80 else "")
                lines.append(f"   KB entry   : \"{matched}\"")
            kb_contra = result.get("kb_contradictions") or []
            if kb_contra:
                lines.append(f"   ⚠️ Mâu thuẫn: {', '.join(kb_contra)}")

        # Web info
        if source_url:
            lines.append(f"🔗  URL         : {source_url}")
        web_title = (result.get("source_title") or "").strip()
        if web_title:
            lines.append(f"📄  Bài nguồn   : {web_title[:100]}{'...' if len(web_title)>100 else ''}")
        snippet = (result.get("source_snippet") or "").strip()
        if snippet:
            lines.append(f"💬  Bằng chứng  : \"{snippet[:200]}{'...' if len(snippet)>200 else ''}\"")
        if result.get("text_sim") is not None and result["text_sim"] > 0:
            lines.append(f"📊  Độ khớp VB  : {result['text_sim'] * 100:.1f}%")
        if result.get("source_credibility"):
            lines.append(f"🏛️  Uy tín nguồn: {result['source_credibility']:.2f} "
                         f"({result.get('source_type', '?')})")

        cb_kws = result.get("clickbait_keywords")
        if cb_kws:
            lines.append(f"🚨  CLICKBAIT    : {', '.join(cb_kws[:4])} (penalty -{result.get('clickbait_penalty', 0)*100:.0f}%)")

        if result.get("keywords"):
            lines.append(f"🔑  TỪ KHÓA     : {', '.join(result['keywords'])}")

        if result.get("saved_to_kb"):
            lines.append("💾  ĐÃ LƯU KB   : Có")

        lines.append("─" * 60)
        output = "\n".join(lines)
        print(output)
        return output
