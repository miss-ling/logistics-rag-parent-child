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


if __name__ == "__main__":
    unittest.main()
