import sys
import unittest
from pathlib import Path

from pypdf.errors import PdfReadError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdf_utils import extract_pdf_text


class PdfTextExtractionTests(unittest.TestCase):
    def test_extracts_text_from_all_pages_of_the_sample_pdf(self):
        sample_pdf = (
            Path(__file__).resolve().parents[1]
            / "Documents"
            / "effectuation-3-pager.pdf"
        )

        extracted_text = extract_pdf_text(sample_pdf.read_bytes())

        self.assertIn("What is effectuation?", extracted_text)
        self.assertIn("Pilot-in-the-plane", extracted_text)
        self.assertIn("This document is intended to be introduced", extracted_text)

    def test_invalid_pdf_raises_a_parser_error(self):
        with self.assertRaises(PdfReadError):
            extract_pdf_text(b"not a PDF")


if __name__ == "__main__":
    unittest.main()
