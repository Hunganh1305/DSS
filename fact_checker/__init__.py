"""
fact_checker — DSSwD Fact-Checking Package

    import fact_checker
    checker = fact_checker.load()
    result  = checker.check("claim cần kiểm tra")
    print(result["verdict"], result["fact_score"])
"""

from pathlib import Path
from typing import Optional

from .core import (
    KnowledgeBase,
    FactChecker,
    KB_PATH,
    SIM_THRESHOLD,
    KB_THRESHOLD,
    DDG_DELAY,
    MAX_DDG_RESULTS,
    SNIPPET_THRESHOLD_TRUE,
    MAX_KB_FEATURES,
    WHITELIST,
    REQUIRED_ENTRY_KEYS,
)

__version__ = "1.0.0"
__all__ = [
    "KnowledgeBase",
    "FactChecker",
    "load",
    "KB_PATH",
    "SIM_THRESHOLD",
    "KB_THRESHOLD",
    "DDG_DELAY",
    "MAX_DDG_RESULTS",
    "SNIPPET_THRESHOLD_TRUE",
    "MAX_KB_FEATURES",
    "WHITELIST",
    "REQUIRED_ENTRY_KEYS",
]

_DEFAULT_KB = Path(__file__).parent.parent / "data" / "kb" / "knowledge_base.json"


def load(kb_path: Optional[str] = None) -> FactChecker:
    path = kb_path or str(_DEFAULT_KB)
    kb = KnowledgeBase(path)
    return FactChecker(kb=kb)
