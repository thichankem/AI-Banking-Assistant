"""Build and serve a local demonstration with an isolated index and chat history."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from agent_banking.config.settings import settings
from agent_banking.vector_db.qdrant_store import publication_scope


def seed_sources(source):
    from docx import Document
    from openpyxl import Workbook

    source.mkdir(parents=True, exist_ok=True)
    guide = source / "Hướng dẫn chuyển tiền mẫu.docx"
    if not guide.exists():
        document = Document()
        document.add_heading("Hướng dẫn chuyển tiền mẫu", 0)
        document.add_paragraph("Tài liệu tình huống giả lập dùng để trình diễn trợ lý AI.")
        document.add_paragraph("Ngày hiệu lực: 01/01/2025.")
        document.add_heading("Chuyển tiền trên ứng dụng", 1)
        for text in ("Chọn Chuyển tiền trong màn hình chính.", "Kiểm tra người thụ hưởng và số tiền.",
                     "Xác nhận yêu cầu và lưu biên nhận."):
            document.add_paragraph(text, style="List Number")
        document.save(guide)
    fees = source / "Biểu phí chuyển tiền mẫu.xlsx"
    if not fees.exists():
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Phí chuyển tiền mẫu"
        sheet.append(["Ngày hiệu lực", "01/01/2025"])
        sheet.append([])
        sheet.append(["Dịch vụ", "Phí VND", "Ghi chú"])
        sheet.append(["Chuyển tiền nội bộ", 0, "Mức phí giả lập"])
        sheet.append(["Chuyển tiền liên ngân hàng", 5000, "Mức phí giả lập"])
        workbook.save(fees)
    return source


def build_demo(workspace, source):
    from agent_banking.chunking.run_chunking import run_auto_chunking
    from agent_banking.pipeline import BankingRAGPipeline

    publication = workspace / "publication"
    run_auto_chunking(source, publication, use_llm=True, use_decision=False, semantic=True, ocr_docx_images=True)
    config = SimpleNamespace(
        ABANK_QDRANT_STORAGE_PATH=str(workspace / "index"), QDRANT_SERVER_URL="", QDRANT_SERVER_API_KEY="",
    )
    pipeline = BankingRAGPipeline(config=config)
    try:
        pipeline.ingest_published_chunks(publication)
        if not pipeline.vector_store.count():
            raise RuntimeError("The demo index is empty after ingestion")
    finally:
        pipeline.close()


def demo_environment(workspace, source):
    return {**os.environ,
            "USE_MEMORY_STORE": "false", "ABANK_KNOWLEDGE_RELEASE_FILE": "",
            "ABANK_QDRANT_SERVER_URL": "", "ABANK_QDRANT_STORAGE_PATH": str(workspace / "index"),
            "ABANK_DOCUMENT_ROOT": str(source), "ABANK_KNOWLEDGE_SCOPE": publication_scope(workspace / "publication"),
            "ABANK_ASSET_ROOT": str(workspace / "publication" / "assets"),
            "ABANK_AGENT_DB": str(workspace / "chats.sqlite3"), "ABANK_OPERATIONS_DB": str(workspace / "operations.sqlite3"),
            "ABANK_SUPPORT_TICKETS_URL": ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "serve"))
    parser.add_argument("--workspace", type=Path, default=Path("agent_banking/outputs/demo"))
    parser.add_argument("--source", type=Path, help="Existing PDF, DOCX and XLSX input directory")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if args.source is None:
        source = seed_sources(workspace / "source")
    else:
        source = args.source.resolve()
    if args.action == "build":
        build_demo(workspace, source)
        return
    if not (workspace / "index" / "meta.json").is_file():
        parser.error("Build the demo index before serving")
    raise SystemExit(subprocess.run(
        [sys.executable, str(settings.ROOT_DIR / "main.py")], cwd=settings.ROOT_DIR,
        env=demo_environment(workspace, source), check=False,
    ).returncode)


if __name__ == "__main__":
    main()
