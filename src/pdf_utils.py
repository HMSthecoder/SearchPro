from io import BytesIO

from pypdf import PdfReader


def extract_pdf_text(pdf_data: bytes) -> str:
    """Extract text from every page of a PDF byte stream."""
    reader = PdfReader(BytesIO(pdf_data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
