"""Unit tests cho DSSwD Fact-Checking Module."""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fact_checker import REQUIRED_ENTRY_KEYS, FactChecker, KnowledgeBase


def _make_temp_kb(entries):
    """Helper: ghi entries ra file tạm, trả về path."""
    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False, encoding="utf-8"
    )
    json.dump(entries, f, ensure_ascii=False)
    f.close()
    return f.name


SAMPLE_ENTRIES = [
    {
        "id": "news_a1b2c3d4",
        "content": "WHO xác nhận biến thể COVID-19 mới XBB.1.5 đang lây lan nhanh tại nhiều quốc gia",
        "verdict": "TIN THẬT",
        "source": "https://vnexpress.net/covid-xbb",
        "checked_at": "2024-03-15",
        "keywords": ["WHO", "COVID-19", "biến thể"],
        "embedding": [round(i * 0.05, 4) for i in range(20)],
    },
    {
        "id": "news_e5f6a7b8",
        "content": "Chính phủ Việt Nam tăng lương tối thiểu vùng năm 2024 thêm 6% từ ngày 1 tháng 7",
        "verdict": "TIN THẬT",
        "source": "https://chinhphu.vn/luong-2024",
        "checked_at": "2024-06-20",
        "keywords": ["lương tối thiểu", "2024", "Việt Nam"],
        "embedding": [round(i * 0.03, 4) for i in range(20)],
    },
    {
        "id": "news_c9d0e1f2",
        "content": "Ăn tỏi đen mỗi ngày có thể chữa khỏi hoàn toàn ung thư giai đoạn cuối",
        "verdict": "KHÔNG XÁC ĐỊNH",
        "source": "",
        "checked_at": "2024-05-10",
        "keywords": ["tỏi đen", "ung thư"],
        "embedding": [round(i * 0.04, 4) for i in range(20)],
    },
]


class TestKBLoad(unittest.TestCase):
    def test_kb_load(self):
        """KB load file mẫu được, len(kb) == 3."""
        path = _make_temp_kb(SAMPLE_ENTRIES)
        try:
            kb = KnowledgeBase(path)
            self.assertEqual(len(kb), 3)
        finally:
            os.unlink(path)


class TestKBSearch(unittest.TestCase):
    def setUp(self):
        self.path = _make_temp_kb(SAMPLE_ENTRIES)
        self.kb = KnowledgeBase(self.path)

    def tearDown(self):
        os.unlink(self.path)

    def test_kb_search_hit(self):
        """Query khớp entry 1: result không None và similarity >= 0.3."""
        result = self.kb.search("WHO xác nhận biến thể COVID-19 mới lây lan nhanh")
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["similarity"], 0.3)

    def test_kb_search_miss(self):
        """Query không liên quan: result phải là None."""
        result = self.kb.search("xyzabc123 không liên quan gì cả blah blah")
        self.assertIsNone(result)


class TestKBAdd(unittest.TestCase):
    def setUp(self):
        self.path = _make_temp_kb(SAMPLE_ENTRIES)
        self.kb = KnowledgeBase(self.path)

    def tearDown(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_kb_add(self):
        """Thêm entry mới tăng len lên 1; đủ 7 keys; duplicate không tăng thêm."""
        initial_len = len(self.kb)
        content = "Đây là nội dung test mới để kiểm tra hàm add trong knowledge base"
        entry = self.kb.add(
            content=content,
            verdict="LIÊN QUAN",
            source="https://test.vn/bai-viet",
            keywords=["test", "kiểm tra"],
        )
        self.assertEqual(len(self.kb), initial_len + 1)
        for key in REQUIRED_ENTRY_KEYS:
            self.assertIn(key, entry, f"Thiếu key: {key}")

        # Gọi lần 2 với cùng content — không tăng
        self.kb.add(
            content=content,
            verdict="LIÊN QUAN",
            source="https://test.vn/bai-viet",
            keywords=["test"],
        )
        self.assertEqual(len(self.kb), initial_len + 1)


class TestKBEmpty(unittest.TestCase):
    def test_kb_empty(self):
        """KB với path không tồn tại: search() trả None, không crash."""
        kb = KnowledgeBase("/tmp/nonexistent_kb_xyz_999.json")
        self.assertIsNone(kb.search("bất kỳ truy vấn nào"))


class TestExtractKeywords(unittest.TestCase):
    def setUp(self):
        path = _make_temp_kb(SAMPLE_ENTRIES)
        kb = KnowledgeBase(path)
        self.checker = FactChecker(kb)
        os.unlink(path)

    def test_extract_keywords(self):
        """extract_keywords trả về list với đúng top_k phần tử."""
        text = "Chính phủ Việt Nam ban hành nghị định tăng lương tối thiểu từ tháng 7 năm 2024"
        for top_k in [3, 5]:
            kws = self.checker.extract_keywords(text, top_k=top_k)
            self.assertIsInstance(kws, list)
            self.assertEqual(len(kws), top_k)


class TestEvaluateSnippet(unittest.TestCase):
    def setUp(self):
        path = _make_temp_kb(SAMPLE_ENTRIES)
        kb = KnowledgeBase(path)
        self.checker = FactChecker(kb)
        os.unlink(path)

    def test_evaluate_snippet_true(self):
        """Claim và snippet rất giống nhau → verdict == TIN THẬT."""
        claim = "WHO xác nhận biến thể COVID-19 mới lây lan nhanh, khuyến cáo tiêm vaccine"
        snippet = "WHO xác nhận biến thể COVID-19 mới đang lây lan nhanh tại nhiều nước, người dân cần tiêm vaccine"
        result = self.checker.evaluate_snippet(claim, snippet)
        self.assertEqual(result["verdict"], "TIN THẬT")

    def test_evaluate_snippet_none(self):
        """Snippet rỗng → verdict == TIN GIẢ và confidence == 0.0."""
        result = self.checker.evaluate_snippet("bất kỳ claim nào", "")
        self.assertEqual(result["verdict"], "TIN GIẢ")
        self.assertEqual(result["confidence"], 0.0)


class TestCheckPipeline(unittest.TestCase):
    def setUp(self):
        self.path = _make_temp_kb(SAMPLE_ENTRIES)
        self.kb = KnowledgeBase(self.path)
        self.checker = FactChecker(self.kb)

    def tearDown(self):
        if os.path.exists(self.path):
            os.unlink(self.path)

    def test_check_kb_hit(self):
        """Khi KB có entry khớp claim, source phải là KB."""
        claim = "WHO xác nhận biến thể COVID-19 mới XBB lây lan nhanh"
        result = self.checker.check(claim)
        self.assertEqual(result["source"], "KB")

    @patch.object(FactChecker, "search_trusted_sources", return_value=[])
    def test_check_no_results(self, mock_search):
        """Khi search trả về [], source == NONE và verdict == KHÔNG XÁC ĐỊNH."""
        claim = "zxcvbnm không tồn tại nội dung này trong bất kỳ nguồn nào"
        result = self.checker.check(claim)
        self.assertEqual(result["source"], "NONE")
        self.assertEqual(result["verdict"], "KHÔNG XÁC ĐỊNH")

    @patch.object(FactChecker, "search_trusted_sources")
    def test_check_search_hit(self, mock_search):
        """KB miss + search trả kết quả → source == SEARCH, có entry được lưu."""
        mock_search.return_value = [
            {
                "title": "Bão Yagi mạnh nhất 30 năm đổ bộ miền Bắc",
                "href": "https://vnexpress.net/bao-yagi-manh-nhat-30-nam-4567.html",
                "body": "Bão số 3 Yagi năm 2024 là cơn bão mạnh nhất đổ bộ vào miền Bắc Việt Nam trong 30 năm qua với sức gió cấp 14",
                "source_domain": "vnexpress.net",
            }
        ]
        claim = "Bão số 3 Yagi năm 2024 là cơn bão mạnh nhất đổ bộ miền Bắc trong 30 năm"
        result = self.checker.check(claim)
        self.assertEqual(result["source"], "SEARCH")
        self.assertIsNotNone(result["entry"])
        self.assertIn(result["verdict"], ("TIN THẬT", "TIN GIẢ"))
        self.assertIsInstance(result["confidence"], float)

    @patch.object(FactChecker, "search_trusted_sources")
    def test_check_search_saves_to_kb(self, mock_search):
        """Sau khi search hit, KB phải tăng lên 1 entry."""
        mock_search.return_value = [
            {
                "title": "Luật Đất đai mới có hiệu lực 2025",
                "href": "https://tuoitre.vn/luat-dat-dai-2025-789.html",
                "body": "Quốc hội Việt Nam thông qua Luật Đất đai sửa đổi, có hiệu lực từ ngày 1 tháng 1 năm 2025",
                "source_domain": "tuoitre.vn",
            }
        ]
        initial_len = len(self.kb)
        claim = "Quốc hội thông qua Luật Đất đai sửa đổi hiệu lực từ 1/1/2025"
        self.checker.check(claim)
        self.assertEqual(len(self.kb), initial_len + 1)


class TestSearchTrustedSources(unittest.TestCase):
    def setUp(self):
        path = _make_temp_kb(SAMPLE_ENTRIES)
        self.kb = KnowledgeBase(path)
        self.checker = FactChecker(self.kb)
        os.unlink(path)

    def _make_ddgs_result(self, href, body="snippet nội dung bài báo"):
        return {"title": "Tiêu đề bài báo", "href": href, "body": body}

    def test_search_filters_whitelist(self):
        """Chỉ giữ kết quả có domain trong WHITELIST, loại kết quả ngoài whitelist."""
        fake_results = [
            self._make_ddgs_result("https://vnexpress.net/tin-tuc-123.html"),
            self._make_ddgs_result("https://facebook.com/post/456"),       # bị loại
            self._make_ddgs_result("https://tuoitre.vn/bai-viet-789.html"),
            self._make_ddgs_result("https://youtube.com/watch?v=abc"),     # bị loại
            self._make_ddgs_result("https://dantri.com.vn/xa-hoi/001.htm"),
        ]

        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.text = MagicMock(return_value=iter(fake_results))

        with patch("fact_checker.FactChecker.search_trusted_sources",
                   wraps=self.checker.search_trusted_sources):
            with patch("ddgs.DDGS", return_value=mock_ddgs):
                results = self.checker.search_trusted_sources(
                    "tin tức thời sự Việt Nam mới nhất"
                )

        domains = [r["source_domain"] for r in results]
        self.assertTrue(all(d in (
            "vtv.vn", "tuoitre.vn", "thanhnien.vn", "vnexpress.net",
            "chinhphu.vn", "dantri.com.vn", "nhandan.vn", "laodong.vn",
            "baochinhphu.vn"
        ) for d in domains), f"Domain ngoài whitelist: {domains}")

    def test_search_result_keys(self):
        """Mỗi result phải có đủ 4 keys: title, href, body, source_domain."""
        fake_results = [
            self._make_ddgs_result("https://vtv.vn/xa-hoi/tin-moi-999.html", "nội dung bài vtv"),
        ]

        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.text = MagicMock(return_value=iter(fake_results))

        with patch("ddgs.DDGS", return_value=mock_ddgs):
            results = self.checker.search_trusted_sources("sốt xuất huyết TP.HCM 2024")

        if results:
            for r in results:
                for key in ("title", "href", "body", "source_domain"):
                    self.assertIn(key, r)

    def test_search_ddgs_exception_returns_empty(self):
        """Khi DDGS ném exception, search_trusted_sources phải trả về []."""
        with patch("ddgs.DDGS", side_effect=Exception("network error")):
            results = self.checker.search_trusted_sources("bất kỳ claim nào")
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
