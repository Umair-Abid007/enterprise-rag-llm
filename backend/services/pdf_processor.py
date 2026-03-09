
"""
PDF Processor — Triple-engine extraction for maximum accuracy:
1. PyMuPDF   → Fast, handles most standard PDFs
2. pdfplumber → Better for tables, complex layouts
3. Tesseract → OCR fallback for scanned/image PDFs
"""
import fitz  # PyMuPDF
import pdfplumber
import re
from pathlib import Path
from loguru import logger
from dataclasses import dataclass
from typing import Optional


@dataclass
class PageContent:
    page_num: int
    text: str
    tables: list[str]
    has_images: bool
    extraction_method: str


@dataclass
class PDFContent:
    filename: str
    total_pages: int
    pages: list[PageContent]
    metadata: dict
    full_text: str
    extraction_quality: str  # "high", "medium", "low"


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'[^\x20-\x7E\n\t\u00C0-\u024F\u0400-\u04FF]', ' ', text)
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    return text.strip()


def extract_tables_from_page(page) -> list[str]:
    tables = []
    try:
        raw_tables = page.extract_tables()
        for table in raw_tables:
            if not table:
                continue
            rows = []
            for row in table:
                cleaned_row = [str(cell or "").strip() for cell in row]
                rows.append(" | ".join(cleaned_row))
            if rows:
                tables.append("\n".join(rows))
    except Exception:
        pass
    return tables


def extract_with_pymupdf(pdf_path: str) -> list[PageContent]:
    pages = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text", sort=True)
        image_list = page.get_images()
        pages.append(PageContent(
            page_num=page_num + 1,
            text=clean_text(text),
            tables=[],
            has_images=len(image_list) > 0,
            extraction_method="pymupdf"
        ))
    doc.close()
    return pages


def extract_with_pdfplumber(pdf_path: str) -> list[PageContent]:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            tables = extract_tables_from_page(page)
            pages.append(PageContent(
                page_num=page_num + 1,
                text=clean_text(text),
                tables=tables,
                has_images=False,
                extraction_method="pdfplumber"
            ))
    return pages


def extract_with_ocr(pdf_path: str) -> list[PageContent]:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        logger.warning("pytesseract not available, skipping OCR")
        return []

    pages = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(300 / 72, 300 / 72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img, lang='eng', config='--psm 6')
        pages.append(PageContent(
            page_num=page_num + 1,
            text=clean_text(text),
            tables=[],
            has_images=True,
            extraction_method="ocr"
        ))
    doc.close()
    return pages


def score_extraction(pages: list[PageContent]) -> float:
    if not pages:
        return 0
    return sum(len(p.text) for p in pages) / len(pages)


def merge_page_content(pymupdf_page: PageContent, plumber_page: PageContent) -> PageContent:
    if len(plumber_page.text) > len(pymupdf_page.text) * 1.1:
        best_text = plumber_page.text
    else:
        best_text = pymupdf_page.text
    tables = plumber_page.tables if plumber_page.tables else []
    return PageContent(
        page_num=pymupdf_page.page_num,
        text=best_text,
        tables=tables,
        has_images=pymupdf_page.has_images,
        extraction_method="hybrid"
    )


def process_pdf(pdf_path: str, filename: str) -> PDFContent:
    logger.info(f"Processing PDF: {filename}")

    pymupdf_pages = extract_with_pymupdf(pdf_path)
    plumber_pages = extract_with_pdfplumber(pdf_path)

    merged_pages = [merge_page_content(p1, p2) for p1, p2 in zip(pymupdf_pages, plumber_pages)]
    merged_score = score_extraction(merged_pages)

    extraction_quality = "high"
    if merged_score < 50:
        logger.warning(f"Low text quality, attempting OCR...")
        ocr_pages = extract_with_ocr(pdf_path)
        if score_extraction(ocr_pages) > merged_score:
            merged_pages = ocr_pages
            extraction_quality = "medium"
        else:
            extraction_quality = "low"
    elif merged_score < 200:
        extraction_quality = "medium"

    full_text_parts = []
    for page in merged_pages:
        page_content = f"[Page {page.page_num}]\n{page.text}"
        if page.tables:
            page_content += "\n\n[Tables]\n" + "\n\n".join(page.tables)
        full_text_parts.append(page_content)

    full_text = "\n\n---\n\n".join(full_text_parts)

    doc = fitz.open(pdf_path)
    metadata = doc.metadata or {}
    doc.close()

    logger.success(f"Extracted {filename}: {len(merged_pages)} pages, quality={extraction_quality}")

    return PDFContent(
        filename=filename,
        total_pages=len(merged_pages),
        pages=merged_pages,
        metadata={
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "pages": len(merged_pages),
        },
        full_text=full_text,
        extraction_quality=extraction_quality
    )
