
import os
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from docx import Document


# ============================================================
# 1. PDF TEXT EXTRACTION
# ============================================================

def extract_text_from_pdf(file_source):

    print("\n===== PDF TEXT EXTRACTION =====")

    reader = PdfReader(file_source)

    pages = []
    extracted_text = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""
        page_text = page_text.strip()

        if page_text:

            pages.append({
                "page_number": page_number,
                "text": page_text
            })

            extracted_text.append(
                f"[Page {page_number}]\n{page_text}"
            )

    final_text = "\n\n".join(extracted_text)

    print("PDF extraction completed.")
    print("Total pages:", len(reader.pages))
    print("Pages with text:", len(pages))
    print("Extracted characters:", len(final_text))

    return {
        "text": final_text,
        "pages": pages,
        "page_count": len(reader.pages)
    }


# ============================================================
# 2. DOCX TEXT EXTRACTION
# ============================================================

def extract_text_from_docx(file_source):

    print("\n===== DOCX TEXT EXTRACTION =====")

    document = Document(file_source)

    extracted_sections = []

    # Extract paragraphs
    for paragraph in document.paragraphs:

        paragraph_text = paragraph.text.strip()

        if paragraph_text:
            extracted_sections.append(paragraph_text)

    # Extract tables
    for table_number, table in enumerate(
        document.tables, start=1
    ):

        table_content = []

        for row in table.rows:

            row_content = [
                cell.text.strip()
                for cell in row.cells
            ]

            if any(row_content):
                table_content.append(" | ".join(row_content))

        if table_content:

            extracted_sections.append(
                f"\n[Table {table_number}]\n"
                + "\n".join(table_content)
            )

    final_text = "\n\n".join(extracted_sections)

    print("DOCX extraction completed.")
    print("Total paragraphs:", len(document.paragraphs))
    print("Total tables:", len(document.tables))
    print("Extracted characters:", len(final_text))

    return {
        "text": final_text,
        "pages": [],
        "page_count": None
    }


# ============================================================
# 3. TXT TEXT EXTRACTION
# ============================================================

def extract_text_from_txt(file_source):

    print("\n===== TXT TEXT EXTRACTION =====")

    if hasattr(file_source, "read"):

        raw_content = file_source.read()

        if isinstance(raw_content, bytes):
            text = raw_content.decode(
                "utf-8-sig",
                errors="replace"
            )
        else:
            text = raw_content

    else:

        with open(file_source, "r", encoding="utf-8-sig",
                  errors="replace") as file:

            text = file.read()

    print("TXT extraction completed.")
    print("Extracted characters:", len(text))

    return {
        "text": text,
        "pages": [],
        "page_count": None
    }


# ============================================================
# 4. COMMON DOCUMENT PROCESSOR
# ============================================================

def _process_document_source(file_source, file_name):

    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":

        result = extract_text_from_pdf(file_source)

    elif extension == ".docx":

        result = extract_text_from_docx(file_source)

    elif extension == ".txt":

        result = extract_text_from_txt(file_source)

    else:

        raise ValueError(
            "Unsupported document format. "
            "Please upload PDF, DOCX or TXT."
        )

    extracted_text = result["text"].strip()

    if not extracted_text:

        raise ValueError(
            f"No readable text was found in {file_name}. "
            "If this is a scanned PDF, OCR may be required."
        )

    return {
        "file_name": file_name,
        "file_type": extension,
        "text": extracted_text,
        "character_count": len(extracted_text),
        "pages": result["pages"],
        "page_count": result["page_count"]
    }


# ============================================================
# 5. PROCESS DOCUMENT FROM FILE PATH
# ============================================================

def process_document(file_path):

    print("\n" + "=" * 55)
    print("       DATAMIND AI - DOCUMENT PROCESSOR")
    print("=" * 55)

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    file_name = os.path.basename(file_path)
    extension = Path(file_name).suffix.lower()

    if extension == ".pdf":

        with open(file_path, "rb") as file:
            return _process_document_source(file, file_name)

    elif extension == ".docx":

        with open(file_path, "rb") as file:
            return _process_document_source(file, file_name)

    elif extension == ".txt":

        return _process_document_source(file_path, file_name)

    else:

        raise ValueError(
            "Unsupported document format. "
            "Use PDF, DOCX or TXT."
        )


# ============================================================
# 6. PROCESS STREAMLIT UPLOADED DOCUMENT
# ============================================================

def process_uploaded_document(uploaded_file):

    print("\n" + "=" * 55)
    print(" DATAMIND AI - UPLOADED DOCUMENT PROCESSING")
    print("=" * 55)

    if uploaded_file is None:

        raise ValueError("No document was provided.")

    file_name = uploaded_file.name

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:

        raise ValueError(
            f"The uploaded file {file_name} is empty."
        )

    extension = Path(file_name).suffix.lower()

    file_stream = BytesIO(file_bytes)

    result = _process_document_source(
        file_stream,
        file_name
    )

    result["file_size_bytes"] = len(file_bytes)

    print("\nDocument processing successful.")
    print("File:", file_name)
    print("Characters:", result["character_count"])

    return result
