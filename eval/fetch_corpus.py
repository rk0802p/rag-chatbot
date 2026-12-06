"""
Downloads and SHA-256 verifies the real public evaluation corpus into eval/corpus/,
and generates the deliberately image-only scanned_ocr_test.pdf for OCR testing.
"""

import hashlib
import json
import ssl
import urllib.request
from pathlib import Path
from typing import Any, Dict

import pymupdf

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
MANIFEST_PATH = CORPUS_DIR / "MANIFEST.json"

SOURCES: Dict[str, Dict[str, Any]] = {
    "ragas_paper": {
        "filename": "ragas_paper.pdf",
        "title": "RAGAS: Automated Evaluation of Retrieval Augmented Generation",
        "source_url": "https://aclanthology.org/2024.eacl-demo.16.pdf",
        "license": "CC BY 4.0",
        "doc_type": "technical_paper",
        "split_assignment": "dev_and_test",
    },
    "nist_csf2": {
        "filename": "nist_csf2.pdf",
        "title": "The NIST Cybersecurity Framework (CSF) 2.0",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        "license": "Public Domain (U.S. Government, 17 U.S.C. 105)",
        "doc_type": "acronym_dense_framework",
        "split_assignment": "dev_and_test",
    },
    "pytest_docs": {
        "filename": "pytest_docs.pdf",
        "title": "pytest Documentation (Release 9.0.x)",
        "source_url": "https://docs.pytest.org/_/downloads/en/9.0.x/pdf/",
        "license": "MIT",
        "doc_type": "software_manual",
        "split_assignment": "dev_and_test",
    },
    "fed_mpr_2024": {
        "filename": "fed_mpr_2024.pdf",
        "title": "Federal Reserve Monetary Policy Report (July 2024)",
        "source_url": "https://www.federalreserve.gov/monetarypolicy/files/20240705_mprfullreport.pdf",
        "license": "Public Domain (U.S. Government, 17 U.S.C. 105)",
        "doc_type": "table_heavy_report",
        "split_assignment": "dev_and_test",
    },
    "nist_ai_600_1": {
        "filename": "nist_ai_600_1.pdf",
        "title": "NIST AI 600-1: Artificial Intelligence Risk Management Framework: Generative AI Profile",
        "source_url": "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
        "license": "Public Domain (U.S. Government, 17 U.S.C. 105)",
        "doc_type": "government_regulatory",
        "split_assignment": "test_only",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


OCR_SOURCE_URL = "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-171r3.pdf"
OCR_SOURCE_PAGES = [6, 7, 8, 9, 10]  # 0-indexed pages 7-11 (content pages, not in digital corpus)


def generate_scanned_pdf(source_pdf: Path, out_pdf: Path, page_indices: list[int] | None = None, dpi: int = 130) -> int:
    """Rasterizes selected pages of source_pdf into an image-only PDF (zero text layer)."""
    src = pymupdf.open(str(source_pdf))
    dst = pymupdf.open()
    indices = page_indices if page_indices is not None else list(range(min(5, len(src))))
    for i in indices:
        if i >= len(src):
            continue
        pix = src[i].get_pixmap(dpi=dpi)
        img_page = dst.new_page(width=src[i].rect.width, height=src[i].rect.height)
        img_page.insert_image(img_page.rect, stream=pix.tobytes("jpg"))
    dst.save(str(out_pdf), deflate=True)
    count = len(dst)
    src.close()
    dst.close()
    return count


def fetch_all(verify_manifest: bool = True) -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    expected_hashes: Dict[str, str] = {}
    if verify_manifest and MANIFEST_PATH.exists():
        manifest_data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for doc in manifest_data.get("documents", []):
            if doc.get("sha256"):
                expected_hashes[doc["doc_id"]] = doc["sha256"]

    ctx = ssl.create_default_context()
    for doc_id, meta in SOURCES.items():
        dest = CORPUS_DIR / meta["filename"]
        if not dest.exists():
            print(f"Downloading {doc_id} from {meta['source_url']}...")
            req = urllib.request.Request(meta["source_url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF-"):
                raise RuntimeError(f"{doc_id} did not return a valid PDF header.")
            dest.write_bytes(data)

        actual_hash = sha256_file(dest)
        if doc_id in expected_hashes and actual_hash != expected_hashes[doc_id]:
            raise RuntimeError(
                f"SHA-256 mismatch for {doc_id}: expected {expected_hashes[doc_id]}, got {actual_hash}"
            )
        doc = pymupdf.open(str(dest))
        pages = len(doc)
        doc.close()
        print(f"  [OK] {doc_id}: {pages} pages, sha256={actual_hash[:16]}...")

    # Generate scanned_ocr_test.pdf from a separate Public Domain PDF (NIST SP 800-171r3)
    scanned_path = CORPUS_DIR / "scanned_ocr_test.pdf"
    if not scanned_path.exists():
        import tempfile
        print(f"Downloading OCR source from {OCR_SOURCE_URL}...")
        req = urllib.request.Request(OCR_SOURCE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
            ocr_src_bytes = resp.read()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(ocr_src_bytes)
            tmp_path = Path(tmp.name)
        try:
            n_pages = generate_scanned_pdf(tmp_path, scanned_path, page_indices=OCR_SOURCE_PAGES, dpi=150)
        finally:
            tmp_path.unlink(missing_ok=True)
        print(f"  [OK] scanned_ocr_test: {n_pages} image-only pages generated.")


if __name__ == "__main__":
    fetch_all()
