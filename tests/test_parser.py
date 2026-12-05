from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import fitz

from boeing_rag.config import Settings
from boeing_rag.parser import MarkItDownPdfParser


class MarkItDownPdfParserTest(unittest.TestCase):
    def test_uses_pymupdf_text_when_markitdown_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "fallback.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text((72, 72), "Fallback parser text")
            document.save(pdf_path)
            document.close()

            settings = Settings(
                parsed_dir=root / "parsed",
                page_image_dir=root / "pages",
                context_cache_dir=root / "context",
                upload_dir=root / "uploads",
            )
            parser = MarkItDownPdfParser(settings)
            parser._convert_local = lambda *_args, **_kwargs: ""

            parsed = parser.parse(
                pdf_path,
                render_pages=False,
                do_ocr=False,
            )

        self.assertEqual(len(parsed.pages), 1)
        self.assertIn("Fallback parser text", parsed.pages[0].text)

    def test_pymupdf_table_extraction_is_primary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "table.pdf"
            document = fitz.open()
            page = document.new_page(width=400, height=300)
            for x in (50, 150, 250, 350):
                page.draw_line(
                    (x, 50),
                    (x, 150),
                    color=(0, 0, 0),
                    width=1,
                )
            for y in (50, 75, 100, 125, 150):
                page.draw_line(
                    (50, y),
                    (350, y),
                    color=(0, 0, 0),
                    width=1,
                )
            for index, value in enumerate(
                ("Item", "Qty", "Price", "A", "2", "10")
            ):
                row, column = divmod(index, 3)
                page.insert_text(
                    (58 + column * 100, 68 + row * 25),
                    value,
                    fontsize=10,
                )
            document.save(pdf_path)
            document.close()

            settings = Settings(
                parsed_dir=root / "parsed",
                page_image_dir=root / "pages",
                context_cache_dir=root / "context",
                upload_dir=root / "uploads",
            )
            parser = MarkItDownPdfParser(settings)
            parser._convert_local = lambda *_args, **_kwargs: ""

            parsed = parser.parse(
                pdf_path,
                render_pages=False,
                do_ocr=False,
            )

        self.assertGreaterEqual(len(parsed.tables), 1)
        table = parsed.tables[0]
        self.assertEqual(table.extraction_method, "pymupdf")
        self.assertIn("Item", table.markdown)
        self.assertIn("Qty", table.markdown)
        self.assertIsNotNone(table.bbox)

    def test_markdown_table_is_fallback_when_pymupdf_finds_none(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            pdf_path = root / "fallback-table.pdf"
            document = fitz.open()
            document.new_page()
            document.save(pdf_path)
            document.close()

            settings = Settings(
                parsed_dir=root / "parsed",
                page_image_dir=root / "pages",
                context_cache_dir=root / "context",
                upload_dir=root / "uploads",
            )
            parser = MarkItDownPdfParser(settings)
            parser._convert_local = lambda *_args, **_kwargs: (
                "| Item | Qty |\n"
                "| --- | --- |\n"
                "| A | 2 |"
            )

            parsed = parser.parse(
                pdf_path,
                render_pages=False,
                do_ocr=False,
            )

        self.assertGreaterEqual(len(parsed.tables), 1)
        table = parsed.tables[0]
        self.assertEqual(table.extraction_method, "markdown_fallback")
        self.assertIn("Item", table.markdown)


if __name__ == "__main__":
    unittest.main()
