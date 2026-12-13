"""Offline integration check with a real FAISS index and synthetic input."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_core.ingest import ensure_vectordb_path, process_uploads
from rag_core.settings import RagSettings

ensure_vectordb_path()
import vector_store
from bench.runner import HeadlessRagRunner


class TestEmbeddings(Embeddings):
    def embed_query(self, text):
        return [float("매출" in text), float("이익" in text)]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def check(folder):
    cfg = RagSettings(faiss_dir=folder / "db", ingest_tmp_dir=folder, pdf_output_dir=folder / "pdf")
    sentinel = folder / "keep.txt"
    sentinel.write_text("keep")
    upload = BytesIO(b"test fixture")
    upload.name = "가상기업_사업보고서.pdf"
    doc = Document(page_content="가상기업의 매출액은 10억 원이다.", metadata={"page": 2})
    with patch("pdf_extractor.extract_documents_from_pdf", return_value=[doc]) as extract, \
            patch("vector_store.build_embeddings", return_value=TestEmbeddings()):
        assert process_uploads([upload, upload], cfg)
        assert process_uploads([upload], cfg)
        extract.assert_called_once()
        assert sentinel.read_text() == "keep"
        db = vector_store.load_vector_store(cfg.faiss_dir)
        runner = HeadlessRagRunner(llm=None, reranker=None, vector_db=db,
                                   parent_map=vector_store.load_parent_docs(cfg.faiss_dir),
                                   retrieval_mode="hybrid_hierarchical", retriever_profile="stable")
        docs = runner.retrieve_only("가상기업 매출액", k=1, fetch_k=4,
                                    company_filter="가상기업", question_type="numeric", use_year_filter=True)
        assert docs and "10억" in docs[0].page_content and docs[0].metadata["page"] == 2


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
    print("OK: duplicate uploads, FAISS persistence, hybrid search and page metadata")
