"""Parse real synthetic PDFs and test hybrid retrieval without external services."""
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fpdf import FPDF

from check_index import TestEmbeddings
from rag_core import RagService
from rag_core.settings import RagSettings


def report(company, year, revenue):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(text=f"{company} reported revenue of {revenue} million USD in {year}.")
    upload = BytesIO(pdf.output())
    upload.name = f"{company}_{year}.pdf"
    return upload


def check(root):
    settings = RagSettings(faiss_dir=root / "db", ingest_tmp_dir=root / "tmp",
                           pdf_output_dir=root / "pdf", use_hybrid_pdf=False)
    service = RagService(settings)
    files = [report("Nova", 2024, 12), report("Nova", 2025, 34), report("Cedar", 2025, 56)]
    with patch("vector_store.build_embeddings", return_value=TestEmbeddings()):
        assert service.process_and_embed_pdfs(files)
        with patch.object(service.retriever, "_load_reranker", return_value=None):
            for company, year, expected in [
                ("Nova", 2025, ["Nova_2025.pdf"]), ("Nova", 2024, ["Nova_2024.pdf"]),
                ("Cedar", 2025, ["Cedar_2025.pdf"]), ("Nova", 2023, []), ("Missing", 2025, []),
            ]:
                question = f"{company} {year} revenue 매출액"
                with patch.object(service.chat_client, "complete_prompt",
                                  side_effect=[json.dumps({"company": company}), "sample answer"]) as chat:
                    result = service.query(question)
                sources = result["sources"]
                assert [s["file"] for s in sources] == expected, (year, sources)
                assert all(s["page"] == 1 and str(year) in s["content"] for s in sources)
                assert chat.call_count == (2 if expected else 1)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
    print("OK: PDF extraction, company and year isolation, missing year, page citations")
