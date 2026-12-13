from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path


# 현재 파일 기준 경로를 우선해, 다른 경로의 동명 모듈이 로드되지 않게 합니다.
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from chunking_config import default_config
from dart_pdf_extractor import extract_documents_from_pdf
from dart_vector_store import (
    add_documents_to_store,
    build_vector_store,
    load_vector_store,
    search,
)


INGESTED_FILES_REGISTRY = "ingested_files.json"


def _compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """PDF 파일의 SHA256 해시를 계산합니다."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _load_registry(persist_dir: Path) -> dict[str, list[dict[str, str]]]:
    """중복 방지용 ingest 레지스트리를 로드합니다."""
    path = persist_dir / INGESTED_FILES_REGISTRY
    if not path.exists():
        return {"items": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data
    except Exception:
        pass
    return {"items": []}


def _save_registry(persist_dir: Path, registry: dict[str, list[dict[str, str]]]) -> None:
    """중복 방지용 ingest 레지스트리를 저장합니다."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    path = persist_dir / INGESTED_FILES_REGISTRY
    path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def _is_already_ingested(registry: dict[str, list[dict[str, str]]], file_hash: str) -> bool:
    return any(item.get("sha256") == file_hash for item in registry.get("items", []))


def _tag_documents(
    docs,
    *,
    company: str,
    year: str | None,
    report_type: str | None,
    file_hash: str,
) -> None:
    """모든 청크 메타데이터에 회사/문서 식별 태그를 추가합니다."""
    for doc in docs:
        meta = dict(doc.metadata or {})
        meta["company"] = company
        if year:
            meta["year"] = year
        if report_type:
            meta["report_type"] = report_type
        meta["source_file_sha256"] = file_hash
        doc.metadata = meta


def _infer_company_from_filename(pdf_path: Path) -> str:
    """파일명에서 회사 식별자를 추론합니다.

    예시
    - samsung_2024_business_report.pdf -> samsung
    - lg-2023-q3.pdf -> lg
    - 네이버_사업보고서_2024.pdf -> 네이버
    """
    stem = pdf_path.stem.strip().lower()
    if not stem:
        return ""

    # 앞 토큰을 회사명으로 사용: _, -, 공백 기준 분리
    token = re.split(r"[_\-\s]+", stem)[0].strip()
    return token


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF -> FAISS ingest 점검 스크립트")
    parser.add_argument(
        "--pdf",
        default=str(BASE_DIR / "sam.pdf"),
        help="처리할 PDF 파일 경로 (기본값: lico/sam.pdf)",
    )
    parser.add_argument(
        "--pdf-dir",
        default="",
        help="일괄 처리할 PDF 폴더 경로 (예: lico/pdfs). 지정 시 --pdf는 무시됩니다.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(BASE_DIR / "pdf_output"),
        help="중간 JSON 출력 경로 (기본값: lico/pdf_output)",
    )
    parser.add_argument(
        "--persist-dir",
        default=str(BASE_DIR / "faiss_db"),
        help="FAISS 저장 경로 (기본값: lico/faiss_db)",
    )
    parser.add_argument(
        "--query",
        default="영업이익",
        help="저장 후 테스트 검색 질의",
    )
    parser.add_argument(
        "--company",
        default="",
        help="회사 식별자 fallback (파일명 자동 추론 실패 시 사용)",
    )
    parser.add_argument(
        "--year",
        default="",
        help="보고 연도 (예: 2024)",
    )
    parser.add_argument(
        "--report-type",
        default="",
        help="문서 유형 (예: annual, quarter, audit)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="이미 같은 파일이 ingest되어 있어도 강제로 추가",
    )
    parser.add_argument(
        "--use-hybrid",
        action="store_true",
        help="opendataloader hybrid 모드 사용",
    )
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir).expanduser().resolve() if args.pdf_dir else None
    pdf_path = Path(args.pdf).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    persist_dir = Path(args.persist_dir).expanduser().resolve()
    fallback_company = args.company.strip().lower()
    year = args.year.strip()
    report_type = args.report_type.strip().lower()

    target_pdfs: list[Path] = []
    if pdf_dir:
        if not pdf_dir.exists() or not pdf_dir.is_dir():
            raise FileNotFoundError(f"PDF 폴더를 찾을 수 없습니다: {pdf_dir}")
        target_pdfs = sorted(pdf_dir.glob("*.pdf"))
        if not target_pdfs:
            raise ValueError(f"PDF 파일이 없습니다: {pdf_dir}")
    else:
        if not pdf_path.exists() or not pdf_path.is_file():
            raise FileNotFoundError(
                "PDF 파일을 찾을 수 없습니다: "
                f"{pdf_path} (예상 기본 경로: {BASE_DIR / 'sam.pdf'})"
            )
        target_pdfs = [pdf_path]

    print(f"[기준 경로] {BASE_DIR}")
    if pdf_dir:
        print(f"[PDF 폴더] {pdf_dir} | 파일 수: {len(target_pdfs)}")
    else:
        print(f"[PDF] {pdf_path}")
    print(f"[출력] {output_dir}")
    print(f"[FAISS] {persist_dir}")
    print(f"[회사명 추론] 파일명 기반 | [fallback] {fallback_company or '-'}")
    print(f"[연도] {year or '-'} | [문서유형] {report_type or '-'}")
    registry = _load_registry(persist_dir)

    cfg = default_config()

    docs = []
    newly_ingested_items: list[dict[str, str]] = []

    # 1단계: PDF 추출 및 중복 필터링
    for target_pdf in target_pdfs:
        company = _infer_company_from_filename(target_pdf) or fallback_company
        if not company:
            raise ValueError(
                f"회사명을 파일명에서 추론하지 못했습니다: {target_pdf.name}. "
                "파일명을 '<회사명>_...' 형태로 바꾸거나 --company를 지정하세요."
            )

        file_hash = _compute_file_sha256(target_pdf)
        if _is_already_ingested(registry, file_hash) and not args.force:
            print(f"[중복 감지] {target_pdf.name} 건너뜀 (이미 ingest됨)")
            continue

        print(f"[추론] {target_pdf.name} -> company={company}")

        file_docs = extract_documents_from_pdf(
            target_pdf,
            output_dir=output_dir,
            use_hybrid=args.use_hybrid,
            config=cfg,
        )
        if not file_docs:
            print(f"[스킵] {target_pdf.name}: 추출 결과가 비어 있음")
            continue

        _tag_documents(
            file_docs,
            company=company,
            year=year or None,
            report_type=report_type or None,
            file_hash=file_hash,
        )
        docs.extend(file_docs)
        newly_ingested_items.append(
            {
                "sha256": file_hash,
                "source": str(target_pdf),
                "company": company,
                "year": year,
                "report_type": report_type,
                "ingested_at": datetime.now().isoformat(timespec="seconds"),
            }
        )

    if not docs:
        print("[완료] 새로 추가할 문서가 없습니다.")
        return

    print(f"총 청크 수: {len(docs)}")
    print(f"첫 번째 청크:\n{docs[0].page_content}")
    print(f"메타데이터: {docs[0].metadata}")

    # 표 청크만 확인
    tables = [d for d in docs if d.metadata.get("element_type") == "table"]
    print(f"\n표 청크 수: {len(tables)}")
    if tables:
        print(f"첫 번째 표:\n{tables[0].page_content}")

    # 2단계: 벡터 DB 저장 확인 (기존 DB가 있으면 append)
    if persist_dir.exists() and any(persist_dir.iterdir()) and (persist_dir / "index.faiss").exists():
        print("[적재] 기존 FAISS를 로드하여 문서를 추가합니다.")
        vs = load_vector_store(persist_dir=persist_dir)
        vs, _ = add_documents_to_store(vs, docs, persist_dir=persist_dir, config=cfg)
    else:
        print("[적재] 새 FAISS를 생성합니다.")
        vs = build_vector_store(docs, persist_dir=persist_dir, config=cfg)

    registry.setdefault("items", []).extend(newly_ingested_items)
    _save_registry(persist_dir, registry)
    print(f"[레지스트리] {persist_dir / INGESTED_FILES_REGISTRY} 저장 완료")

    # 3단계: 검색 확인 (LLM 없이)
    results = search(vs, args.query, k=3)
    for r in results:
        page = r.metadata.get("page", "?")
        section = r.metadata.get("section", "")
        print(f"\n[p.{page}] {section}")
        print(r.page_content[:200])


if __name__ == "__main__":
    main()
