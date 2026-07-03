"""
rebuild_kb.py — Tối ưu hoá Knowledge Base hiện có

Làm 2 việc:
  1. Regenerate keywords cho tất cả entries dùng corpus-level TF-IDF
  2. Generate 768-dim semantic embeddings bằng Vietnamese SimCSE model

Dùng:
    python3 rebuild_kb.py                        # keywords + embeddings
    python3 rebuild_kb.py --keywords-only        # chỉ fix keywords
    python3 rebuild_kb.py --dry-run              # preview, không ghi
    python3 rebuild_kb.py --batch-size 16        # giảm batch nếu RAM thiếu
    python3 rebuild_kb.py --model <hf-model-id>  # đổi model
"""

import sys
import json
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

KB_PATH = Path(__file__).parent / "data" / "kb" / "knowledge_base.json"

DEFAULT_MODEL = "VoVanPhuc/sup-SimCSE-VietNamese-phobert-base"
DEFAULT_BATCH  = 32
TOP_K_KEYWORDS = 5
EMB_ROUND      = 5   # decimal places khi lưu vào JSON


# ---------------------------------------------------------------------------
# Keyword extraction
# ---------------------------------------------------------------------------

def extract_corpus_keywords(texts: list[str], top_k: int = TOP_K_KEYWORDS) -> list[list[str]]:
    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 1),
        token_pattern=r"(?u)\b[^\W\d_]{2,}\b",
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    result = []
    for i in range(tfidf_matrix.shape[0]):
        row = tfidf_matrix[i].toarray()[0]
        top_idx = np.argsort(row)[::-1][:top_k]
        kws = [feature_names[j] for j in top_idx if row[j] > 0]
        result.append(kws)
    return result


# ---------------------------------------------------------------------------
# Embedding generation
# ---------------------------------------------------------------------------

def _mean_pool(token_embeddings, attention_mask):
    import torch
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)


def generate_embeddings(texts: list[str], model_name: str, batch_size: int) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    print(f"  Đang tải model: {model_name} ...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    print(f"  Model loaded.\n")

    all_embs = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    with torch.no_grad():
        for b_idx in range(total_batches):
            batch = texts[b_idx * batch_size : (b_idx + 1) * batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            output  = model(**encoded)
            pooled  = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
            normed  = F.normalize(pooled, p=2, dim=1)
            all_embs.append(normed.cpu().numpy())

            if (b_idx + 1) % 10 == 0 or b_idx == total_batches - 1:
                done = min((b_idx + 1) * batch_size, len(texts))
                print(f"  [{done:>5}/{len(texts)}] batches encoded...")

    return np.vstack(all_embs)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def rebuild(
    dry_run: bool      = False,
    keywords_only: bool = False,
    model_name: str    = DEFAULT_MODEL,
    batch_size: int    = DEFAULT_BATCH,
):
    print(f"\n{'='*60}")
    print("  Rebuild Knowledge Base")
    print(f"{'='*60}\n")

    with open(KB_PATH, encoding="utf-8") as f:
        entries = json.load(f)

    total = len(entries)
    no_emb = sum(1 for e in entries if not e.get("embedding"))
    print(f"  Tổng entries     : {total}")
    print(f"  Thiếu embedding  : {no_emb}")
    print()

    texts = [e["content"] for e in entries]

    # ── 1. Keywords ──────────────────────────────────────────────────────
    print("  [1/2] Regenerate keywords (corpus TF-IDF)...")
    all_kws = extract_corpus_keywords(texts)
    kw_changed = sum(
        1 for i, e in enumerate(entries) if all_kws[i] and all_kws[i] != e.get("keywords")
    )
    print(f"  Keywords sẽ cập nhật: {kw_changed}/{total}")

    # ── 2. Embeddings ────────────────────────────────────────────────────
    emb_matrix = None
    if not keywords_only:
        print(f"\n  [2/2] Generate embeddings ({model_name})...")
        emb_matrix = generate_embeddings(texts, model_name, batch_size)
        print(f"  Embedding shape: {emb_matrix.shape}")

    if dry_run:
        print("\n  [DRY RUN] Không ghi file. Bỏ --dry-run để áp dụng.\n")
        return

    # ── Apply ─────────────────────────────────────────────────────────────
    for i, entry in enumerate(entries):
        if all_kws[i]:
            entry["keywords"] = all_kws[i]
        if emb_matrix is not None:
            entry["embedding"] = [round(float(v), EMB_ROUND) for v in emb_matrix[i]]

    with open(KB_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

    emb_label = f"{emb_matrix.shape[1]}-dim" if emb_matrix is not None else "không đổi"
    print(f"\n  ✅ Keywords cập nhật : {kw_changed}/{total}")
    print(f"  ✅ Embeddings        : {total}/{total} ({emb_label})")
    print(f"  ✅ Đã lưu            : {KB_PATH}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    args          = sys.argv[1:]
    dry_run       = "--dry-run"       in args
    keywords_only = "--keywords-only" in args

    model_name = DEFAULT_MODEL
    if "--model" in args:
        model_name = args[args.index("--model") + 1]

    batch_size = DEFAULT_BATCH
    if "--batch-size" in args:
        batch_size = int(args[args.index("--batch-size") + 1])

    rebuild(
        dry_run=dry_run,
        keywords_only=keywords_only,
        model_name=model_name,
        batch_size=batch_size,
    )
