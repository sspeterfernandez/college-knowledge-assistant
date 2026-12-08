
import pymupdf


def extract_text_from_pdf(pdf_bytes):
    """
    Extract text from every page of an uploaded PDF.

    Returns a list containing page numbers and extracted text.
    """
    document = pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text().strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    document.close()

    if not pages:
        raise ValueError(
            "No readable text found in this PDF. "
            "It may be a scanned document."
        )

    return pages
