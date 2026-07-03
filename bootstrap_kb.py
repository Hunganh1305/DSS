"""
bootstrap_kb.py — Nạp dataset vào Knowledge Base

    python3 bootstrap_kb.py                  # nạp toàn bộ
    python3 bootstrap_kb.py --max 500        # giới hạn 500 entries
    python3 bootstrap_kb.py --dry-run        # chỉ xem report, không ghi KB
"""

import sys
import re
import json
import hashlib
from datetime import datetime
from typing import Optional
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

DATASET_PATH = Path(__file__).parent / "data" / "dataset" / "news_dataset.csv"
KB_PATH      = Path(__file__).parent / "data" / "kb" / "knowledge_base.json"

MIN_TEXT_LEN = 30
MAX_TEXT_LEN = 600
SAVE_EVERY   = 500

LABEL_MAP = {0: "TIN THẬT", 1: "TIN GIẢ"}

NOISE_RE = re.compile(r"^(\s*<URL>\s*|\s*<EMAIL>\s*|\s*\[<URL>\]\(<URL>\)\s*)$", re.I)


def clean_text(text) -> Optional[str]:
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    if NOISE_RE.match(text):
        return None
    if len(text) < MIN_TEXT_LEN:
        return None
    return text[:MAX_TEXT_LEN]


def get_source_url(source) -> str:
    if not isinstance(source, str):
        return ""
    source = source.strip()
    if source.lower() in ("facebook", "facebook.com", ""):
        return ""
    if source.startswith("http"):
        return source
    return "https://" + source


def load_and_clean(path: Path):
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    original_len = len(df)
    df["text_clean"] = df["text"].apply(clean_text)
    df = df[df["text_clean"].notna()].copy()
    df["verdict"]    = df["label"].map(LABEL_MAP)
    df["source_url"] = df["source"].apply(get_source_url)
    removed = original_len - len(df)
    return df, original_len, removed


def print_report(df: pd.DataFrame, original_len: int, removed: int):
    print("=" * 60)
    print("  DATASET REPORT")
    print("=" * 60)
    print(f"  File        : {DATASET_PATH.name}")
    print(f"  Rows gốc    : {original_len}")
    print(f"  Đã lọc bỏ  : {removed}")
    print(f"  Còn lại     : {len(df)}")
    print()
    print("  Phân phối verdict:")
    for verdict, cnt in df["verdict"].value_counts().items():
        pct = cnt / len(df) * 100
        print(f"    {verdict:<20} : {cnt:>5}  ({pct:.1f}%)")
    print()
    avg_len = df["text_clean"].str.len().mean()
    print(f"  Độ dài text TB  : {avg_len:.0f} ký tự (sau truncate {MAX_TEXT_LEN})")
    print(f"  Có source URL   : {(df['source_url'] != '').sum()} rows")
    print("=" * 60)


def _make_entry(text: str, verdict: str, source: str, keywords: list) -> dict:
    entry_id = "news_" + hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return {
        "id":         entry_id,
        "content":    text,
        "verdict":    verdict,
        "source":     source,
        "checked_at": datetime.now().strftime("%Y-%m-%d"),
        "keywords":   keywords,
        "embedding":  [],
    }


def _save_kb(path: Path, entries: list):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)


def bootstrap(max_entries: Optional[int] = None, dry_run: bool = False):
    print(f"\n{'='*60}")
    print("  DSSwD — Bootstrap Knowledge Base từ Dataset")
    print(f"{'='*60}\n")

    df, original_len, removed = load_and_clean(DATASET_PATH)
    print_report(df, original_len, removed)

    if max_entries:
        df = df.head(max_entries)
        print(f"\n  Giới hạn: chỉ nạp {max_entries} entries đầu tiên.")

    if dry_run:
        print("\n  [DRY RUN] Không ghi KB. Bỏ --dry-run để nạp thật.\n")
        return

    try:
        with open(KB_PATH, encoding="utf-8") as f:
            entries = json.load(f)
    except FileNotFoundError:
        entries = []

    before = len(entries)
    existing_ids = {e["id"] for e in entries}

    print(f"\n  Bắt đầu nạp {len(df)} entries vào KB...")
    print(f"  KB path: {KB_PATH}\n")

    # Collect new entries first (no keywords yet)
    new_texts, new_rows = [], []
    skipped = 0
    for row in df.itertuples():
        entry_id = "news_" + hashlib.md5(row.text_clean.encode("utf-8")).hexdigest()[:8]
        if entry_id in existing_ids:
            skipped += 1
        else:
            new_texts.append(row.text_clean)
            new_rows.append(row)

    # Fit corpus-level TF-IDF on all texts (existing + new) for proper keyword extraction
    all_texts = [e["content"] for e in entries] + new_texts
    kw_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 1),
                                    token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
    tfidf_matrix = kw_vectorizer.fit_transform(all_texts)
    feature_names = kw_vectorizer.get_feature_names_out()
    offset = len(entries)  # new entries start at this row index

    added = 0
    for local_i, row in enumerate(new_rows):
        row_vec = tfidf_matrix[offset + local_i].toarray()[0]
        top_idx = np.argsort(row_vec)[::-1][:5]
        keywords = [feature_names[j] for j in top_idx if row_vec[j] > 0]
        if not keywords:
            keywords = [w for w in row.text_clean.split() if len(w) > 2][:5]

        entry = _make_entry(row.text_clean, row.verdict, row.source_url, keywords)
        entries.append(entry)
        existing_ids.add(entry["id"])
        added += 1

        i = skipped + added
        if added % SAVE_EVERY == 0:
            _save_kb(KB_PATH, entries)
            print(f"  [{i:>5}/{len(df)}] added={added}  skipped(dup)={skipped}  KB size={len(entries)}")

    _save_kb(KB_PATH, entries)

    print(f"\n{'='*60}")
    print("  HOÀN THÀNH")
    print(f"  KB trước : {before} entries")
    print(f"  Đã thêm  : {added} entries mới")
    print(f"  Bỏ qua   : {skipped} (duplicate)")
    print(f"  KB sau   : {len(entries)} entries")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    args        = sys.argv[1:]
    dry_run     = "--dry-run" in args
    max_entries = None
    if "--max" in args:
        idx         = args.index("--max")
        max_entries = int(args[idx + 1])

    bootstrap(max_entries=max_entries, dry_run=dry_run)
