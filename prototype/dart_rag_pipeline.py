"""
DART RAG 파이프라인

dart_pdf_extractor + dart_vector_store를 결합한 종단간(end-to-end) 파이프라인입니다.
GGUF LLM + FAISS 벡터 검색 기반으로 동작하며, 임베딩은 Ollama/HuggingFace를 자동 지원합니다.

사용 예시:
    pipeline = DartRagPipeline(model_id="Qwen/Qwen2.5-7B-Instruct")
    pipeline.ingest("reports/삼성전자_2023.pdf")
    answer = pipeline.query("2023년 삼성전자의 영업이익은 얼마입니까?")
    print(answer["answer"])
    print(answer["sources"])
"""

import json
import re
import os
from pathlib import Path
from typing import Any

from langchain_huggingface import HuggingFacePipeline
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from chunking_config import ChunkingConfig, default_config
from dart_pdf_extractor import extract_documents_from_pdf, extract_documents_from_folder
from dart_vector_store import (
    _matches_company,
    add_documents_to_store,
    build_vector_store,
    enrich_with_page_tables,
    format_sources,
    load_parent_docs,
    load_vector_store,
    retrieve_parent_documents,
)


# ---------------------------------------------------------------------------
# 1. 질문 유형 라우팅
# ---------------------------------------------------------------------------

_NUMERIC_RE = re.compile(
    r"매출|영업이익|당기순이익|순이익|자산|부채|자본|현금|%|증감|전년|얼마|몇|수익|비용|금액|규모"
    r"|주당이익|주당순이익|EPS|주당|배당|발행주식|주식수|주식총수|총수|총주식"
)
_COMPARE_RE = re.compile(
    r"비교|차이|변화|추이|대비|증가|감소|왜|이유|원인|리스크|분석"
)


def _strip_think_blocks(text: str) -> str:
    """Qwen 계열 모델의 사고문을 제거합니다.

    처리 대상:
    - <think>...</think> XML 블록 (Qwen3 기본 thinking 태그)
    - "Thinking Process:", "Thought:", "Step N." 등으로 시작하는
      평문 사고 섹션 (태그 없이 thinking이 출력되는 경우)
    """
    if not text:
        return ""

    # 1) XML think 태그 및 환각 ref 태그 제거
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    cleaned = re.sub(r"<ref>.*?</ref>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    # 닫히지 않은 <ref> 이후 내용도 제거 (stop token으로 잘린 경우)
    cleaned = re.sub(r"<ref>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    # 2) 평문 thinking 헤더로 시작하는 전체 블록 제거
    #    "Thinking Process:", "Thought:", "Let me think" 등이 답변 맨 앞에 오는 경우
    #    [답변] 이후 구간만 남깁니다.
    thinking_header = re.compile(
        r"^(Thinking Process|Thought|Let me (think|analyze|check)|"
        r"분석|사고 과정|풀이 과정)\s*[:\-]?",
        re.IGNORECASE | re.MULTILINE,
    )
    if thinking_header.match(cleaned.lstrip()):
        # 첫 번째 사고 블록 이후 내용 전체를 답변으로 취급 (마지막 블록만 선택하면 중간 내용이 유실됨)
        parts = re.split(r"\n\s*\n", cleaned.strip(), maxsplit=1)
        if len(parts) > 1:
            cleaned = parts[1].strip()

    return cleaned.strip()


def _classify_question(question: str) -> str:
    """수치형 / 비교형 / 설명형으로 질문을 분류합니다."""
    if _NUMERIC_RE.search(question):
        return "numeric"
    if _COMPARE_RE.search(question):
        return "compare"
    return "descriptive"


def _get_dynamic_k(q_type: str) -> tuple[int, int]:
    """질문 유형별 (k, fetch_k) 반환. compare는 후보를 더 넓게 확보합니다."""
    if q_type == "compare":
        return 7, 20
    return 5, 15


# ---------------------------------------------------------------------------
# 2. 프롬프트
# ---------------------------------------------------------------------------

QUERY_REWRITE_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""당신은 문서 검색 전문가입니다.
아래 [사용자 질문]을 벡터 DB 검색에 최적화된 형식으로 분석하십시오.
대상 기업명이 있다면 "company" 속성에 그 핵심 이름(예: nexon, samsung, sam 등)을,
기업명을 제외한 나머지 검색 키워드(수치, 기간 중심)를 "query" 속성에 담아 JSON 형태로만 출력하십시오.

출력 예시:
{{
  "company": "nexon",
  "query": "Q4 2025 Japan 매출 영업이익"
}}

[사용자 질문]
{question}
""",
)

DART_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""당신은 한국 기업 공시(DART) 분석 전문가입니다.
아래 공시 문서를 읽고 [질문]에 답하십시오.
질문의 대상 기업(예: nexon)과 연도(예: 2025)가 문서와 정확히 일치하는 정보만 답변하세요.
다른 기업의 정보나 다른 연도의 정보는 무시하십시오.
문서에 질문과 일치하는 답이 있으면 반드시 답하고, 근거 문서 번호를 명시하십시오.
문서에서 전혀 찾을 수 없는 경우에만 "확인 불가"라고 답하십시오.

[공시 문서]
{context}

[질문]
{question}

[답변]""",
)


# ---------------------------------------------------------------------------
# 2. 파이프라인 클래스
# ---------------------------------------------------------------------------

def _build_local_llm(
    model_path: str,
    max_new_tokens: int,
    temperature: float,
) -> Any:
    """
    GGUF 모델을 llama-cpp-python으로 로드합니다.

    RTX 5070 (12GB) 기준:
        n_gpu_layers=-1  → 모든 레이어를 GPU에 올림
        n_ctx=8192       → 컨텍스트 윈도우 (KV캐시 ~2GB 사용)
        Q4_K_M 기준 모델 ~5GB + KV캐시 ~2GB = 총 ~7GB 사용
    """
    path_obj = Path(model_path)
    # 로컬 HF 디렉터리(예: lico/models/gemma-4-E4B)는 HF 경로로 처리해야 하므로,
    # GGUF 판정은 .gguf 파일일 때만 수행합니다.
    is_gguf = path_obj.suffix.lower() == ".gguf" or (
        path_obj.is_file() and "gguf" in path_obj.name.lower()
    )

    if is_gguf:
        print(f"[LLM] GGUF 모델 로드 중: {model_path}")
        try:
            from langchain_community.llms import LlamaCpp
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "langchain_community 가 설치되어 있지 않습니다. "
                "GGUF(LlamaCpp) 모드에서 필요합니다. 설치: pip install langchain-community"
            ) from exc

        return LlamaCpp(
            model_path=model_path,
            n_gpu_layers=-1,       # 전체 레이어 GPU 오프로드
            n_ctx=16384,           # 컨텍스트 길이 (thinking 모드시 사고문이 길어지므로 여유 확보)
            n_batch=512,           # 프롬프트 처리 배치 크기
            max_tokens=max_new_tokens,
            temperature=temperature,
            stop=["[질문]"],
            verbose=False,
        )

    def _load_tokenizer_with_fallback(model_id: str):
        """Fast tokenizer 호환 이슈가 있을 때 slow tokenizer로 자동 폴백합니다."""
        try:
            return AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
            )
        except AttributeError as e:
            # gemma tokenizer_config의 extra_special_tokens 형식 차이로
            # fast tokenizer 초기화가 실패하는 케이스를 우회합니다.
            if "'list' object has no attribute 'keys'" not in str(e):
                raise
            print("[LLM] 경고: fast tokenizer 설정 충돌. 설정 보정 후 fast tokenizer를 재시도합니다.")
            try:
                # 일부 gemma 체크포인트에서 extra_special_tokens가 list로 저장되어
                # fast tokenizer 초기화 시 .keys() 호출에서 실패합니다.
                return AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    use_fast=True,
                    extra_special_tokens={},
                )
            except Exception:
                print("[LLM] 경고: 보정된 fast tokenizer도 실패. slow tokenizer로 재시도합니다.")
                return AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    use_fast=False,
                )

    # HF model id 경로 (예: Qwen/Qwen3.5-4B)
    print(f"[LLM] HF 모델 로드 중: {model_path}")
    resolved_model_id = model_path
    try:
        tokenizer = _load_tokenizer_with_fallback(resolved_model_id)
        model = AutoModelForCausalLM.from_pretrained(
            resolved_model_id,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
    except ValueError as e:
        # 일부 transformers 버전은 qwen3_5 아키텍처를 아직 인식하지 못함
        if "qwen3_5" not in str(e):
            raise

        fallback_id = "Qwen/Qwen3-4B-Instruct-2507"
        print(
            f"[LLM] 경고: {model_path} 로드 실패(qwen3_5 미지원). "
            f"대체 모델 {fallback_id} 로 실행합니다."
        )
        resolved_model_id = fallback_id
        tokenizer = _load_tokenizer_with_fallback(resolved_model_id)
        model = AutoModelForCausalLM.from_pretrained(
            resolved_model_id,
            torch_dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        )
    # transformers 버전 호환을 위해 generation_config는 모델 객체에만 설정하고,
    # pipeline()에는 중복 전달하지 않습니다.
    model.generation_config.max_new_tokens = max_new_tokens
    model.generation_config.temperature = temperature
    model.generation_config.repetition_penalty = 1.15
    model.generation_config.do_sample = True
    # max_length 기본값(20)이 max_new_tokens와 충돌해 경고를 냅니다.
    # max_new_tokens가 우선하므로 max_length를 큰 값으로 덮어 경고를 억제합니다.
    model.generation_config.max_length = max_new_tokens + 4096

    text_gen = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
    )
    return HuggingFacePipeline(pipeline=text_gen)


class DartRagPipeline:
    """
    DART 사업보고서 RAG 파이프라인

    Parameters
    ----------
    model_path      : GGUF 파일 경로 (예: "models/Qwen3.5-9B-Q4_K_M.gguf")
    persist_dir     : FAISS 저장 경로
    embedding_model : 로컬 경로 또는 HuggingFace 임베딩 모델
    max_new_tokens  : 생성할 최대 토큰 수
    temperature     : 샘플링 온도
    use_hybrid      : opendataloader-pdf 하이브리드 모드 여부
    """

    def __init__(
        self,
        model_path: str = "models/Qwen3.5-9B-Q4_K_M.gguf",
        persist_dir: str | Path = "faiss_db",
        embedding_model: str = "models/Qwen3-Embedding-0.6B",
        max_new_tokens: int = 2048,
        temperature: float = 0.1,
        use_hybrid: bool = True,
        max_context_chars_per_doc: int = 1200,
        *,
        config: ChunkingConfig | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.use_hybrid = use_hybrid
        self.embedding_model = embedding_model
        self.max_context_chars_per_doc = max_context_chars_per_doc
        self.config: ChunkingConfig = config if config is not None else default_config()

        self.llm = _build_local_llm(model_path, max_new_tokens, temperature)

        # 벡터 스토어 (기존 DB가 있으면 로드, 없으면 ingest 후 생성)
        self.vector_store = None
        self.parent_docs_map: dict[str, Any] = {}
        if self.persist_dir.exists() and any(self.persist_dir.iterdir()):
            print(f"[로드] 기존 FAISS: {persist_dir}")
            self.vector_store = load_vector_store(persist_dir, embedding_model)
            self.parent_docs_map = load_parent_docs(persist_dir)

    # ------------------------------------------------------------------
    # 문서 수집
    # ------------------------------------------------------------------

    def ingest(
        self,
        path: str | Path,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        pdf_output_dir: str | Path = "pdf_output",
        company: str = "",
        year: str | None = None,
        report_type: str | None = None,
        file_hash: str = "",
    ) -> None:
        """
        PDF 파일 또는 폴더를 파싱해 벡터 DB에 저장합니다.
        기존 DB가 있으면 추가(add)합니다.

        Parameters
        ----------
        path           : PDF 파일 경로 또는 PDF가 있는 폴더 경로
        chunk_size     : 텍스트 청크 최대 글자 수
        chunk_overlap  : 청크 간 중복 글자 수
        pdf_output_dir : opendataloader-pdf JSON 중간 결과 저장 경로
        company        : 회사 식별자 (예: "nexon"). company_filter 매칭에 사용됨
        year           : 보고서 연도 (예: "2024")
        report_type    : 보고서 유형 (예: "사업보고서")
        file_hash      : 원본 파일 SHA-256 (중복 수집 방지용)
        """
        path = Path(path)

        if path.is_dir():
            documents = extract_documents_from_folder(
                path, output_dir=pdf_output_dir, use_hybrid=self.use_hybrid,
                config=self.config,
            )
        elif path.suffix.lower() == ".pdf":
            documents = extract_documents_from_pdf(
                path, output_dir=pdf_output_dir, use_hybrid=self.use_hybrid,
                config=self.config,
            )
        else:
            raise ValueError(f"PDF 파일 또는 폴더 경로를 입력하세요: {path}")

        if company or year or report_type or file_hash:
            for doc in documents:
                meta = dict(doc.metadata or {})
                if company:
                    meta["company"] = company.strip().lower()
                if year:
                    meta["year"] = year
                if report_type:
                    meta["report_type"] = report_type
                if file_hash:
                    meta["source_file_sha256"] = file_hash
                doc.metadata = meta

        if self.vector_store is None:
            # 최초 생성
            self.vector_store = build_vector_store(
                documents,
                persist_dir=self.persist_dir,
                embedding_model=self.embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                config=self.config,
            )
            self.parent_docs_map = load_parent_docs(self.persist_dir)
        else:
            # 기존 DB에 추가 (parent-child 매핑 동시 갱신)
            self.vector_store, self.parent_docs_map = add_documents_to_store(
                self.vector_store,
                documents,
                persist_dir=self.persist_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                config=self.config,
            )
            print("[추가 완료] 기존 FAISS(parent-child)에 문서를 추가했습니다.")

    def _format_docs(self, docs: list[Any]) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            src = Path(doc.metadata.get("source", "")).name
            page = doc.metadata.get("page", "?")
            content = doc.page_content
            if len(content) > self.max_context_chars_per_doc:
                content = content[: self.max_context_chars_per_doc] + "\n...[truncated]"
            parts.append(f"[문서 {i} - {src} p.{page}]\n{content}")
        return "\n\n".join(parts)

    def _retrieve_docs(self, query: str, k: int, fetch_k: int, company_filter: str = "") -> list[Any]:
        if self.vector_store is None:
            return []

        filter_func: Any = None
        if company_filter:
            def _filter(metadata: dict) -> bool:
                return _matches_company(metadata, company_filter)
            filter_func = _filter

        return retrieve_parent_documents(
            self.vector_store,
            self.parent_docs_map,
            query,
            k=k,
            fetch_k=fetch_k,
            lambda_mult=0.7,
            filter=filter_func,
            config=self.config,
        )

    # ------------------------------------------------------------------
    # 질의응답
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        k: int | None = None,
        return_source_docs: bool = True,
        debug: bool = False,
    ) -> dict[str, Any]:
        """
        RAG 기반 질의응답 수행

        Parameters
        ----------
        k : 검색 청크 수. None이면 질문 유형에 따라 자동 결정
            numeric/descriptive → 6, compare → 10

        Returns
        -------
        {
            "answer": str,
            "sources": str,
            "source_docs": list,
            "question_type": str,  # 분류된 질문 유형
        }
        """
        if self.vector_store is None:
            raise RuntimeError("먼저 ingest()로 문서를 로드하세요.")

        q_type = _classify_question(question)
        auto_k, fetch_k = _get_dynamic_k(q_type)
        k = k if k is not None else auto_k

        if debug:
            print(f"\n[라우팅] 질문 유형: {q_type} | k={k}, fetch_k={fetch_k}")

        chain = (
            RunnablePassthrough.assign(
                context=lambda x: self._format_docs(x["source_docs"]),
            )
            | DART_PROMPT
            | self.llm.bind(stop=["[질문]", "\n[질문]", "[질문]\n", "<ref>"])
            | StrOutputParser()
        )

        source_docs = self._retrieve_docs(question, k=k, fetch_k=fetch_k)
        source_docs = enrich_with_page_tables(self.vector_store, source_docs, config=self.config)

        if debug:
            print("\n[DEBUG] LLM에 전달되는 컨텍스트:")
            print("-" * 40)
            print(format_docs(source_docs))
            print("-" * 40)

        answer = chain.invoke({"source_docs": source_docs, "question": question})
        answer = _strip_think_blocks(answer)

        return {
            "answer": answer.strip(),
            "sources": format_sources(source_docs),
            "source_docs": source_docs if return_source_docs else [],
            "question_type": q_type,
        }

    # ------------------------------------------------------------------
    # Query Rewriting RAG
    # ------------------------------------------------------------------

    def query_with_rewrite(
        self,
        question: str,
        k: int | None = None,
        return_source_docs: bool = True,
        debug: bool = False,
    ) -> dict[str, Any]:
        """
        원문 + LLM rewrite 쿼리를 모두 검색해 합산(dedup) 후 답변합니다.

        흐름
        ----
        1. 질문 유형 분류 → 동적 k 결정
        2. LLM → 검색 최적화 쿼리 재작성
        3. 원문으로 MMR 검색 (폴백 역할)
        4. rewrite 쿼리로 MMR 검색
        5. 두 결과를 합산 후 page_content 앞 150자 기준 중복 제거
        6. 원본 질문으로 최종 답변 생성

        Returns
        -------
        {
            "rewritten_query": str,
            "answer": str,
            "sources": str,
            "source_docs": list,
            "question_type": str,
        }
        """
        if self.vector_store is None:
            raise RuntimeError("먼저 ingest()로 문서를 로드하세요.")

        # Step 1: 라우팅 + 동적 k
        q_type = _classify_question(question)
        auto_k, fetch_k = _get_dynamic_k(q_type)
        k = k if k is not None else auto_k

        # Step 2: 쿼리 재작성
        rewrite_chain = QUERY_REWRITE_PROMPT | self.llm.bind(stop=["}\n```", "}\n\n", "}\n"]) | StrOutputParser()
        rewritten_raw = rewrite_chain.invoke({"question": question}).strip()
        rewritten_clean = _strip_think_blocks(rewritten_raw)

        rewritten_query = question
        company_filter = ""

        # JSON 추출 시도
        match = re.search(r"\{.*\}", rewritten_clean, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                rewritten_query = (parsed.get("query") or "").strip() or question
                company_filter = (parsed.get("company") or "").strip()
            except json.JSONDecodeError as e:
                print(f"[Query Rewrite] JSON 파싱 실패: {e}. raw={rewritten_clean[:150]!r}")
        else:
            # 모델이 JSON 형식을 따르지 않은 경우 — 원본 질문을 쿼리로 유지하고
            # raw output의 첫 줄에서 알파벳/한글 토큰을 회사명 후보로 추출 시도
            print(f"[Query Rewrite] JSON 블록 없음. raw={rewritten_clean[:150]!r}")
            first_line = rewritten_clean.splitlines()[0] if rewritten_clean else ""
            _company_candidate = re.search(r"[A-Za-z가-힣]{2,}", first_line)
            if _company_candidate:
                company_filter = _company_candidate.group(0).strip().lower()

        # company_filter를 인덱스에 실제 존재하는 값으로 정규화
        if self.parent_docs_map:
            known_companies = {
                str((pd.metadata or {}).get("company", "")).strip().lower()
                for pd in self.parent_docs_map.values()
            }
            known_companies.discard("")

            if company_filter:
                # LLM이 "samsung electronics" 나 "현대 자동차"(공백) 같이 반환하면 exact match 실패 →
                # 1) 공백 제거 후 재시도, 2) 포함 관계로 가장 긴 토큰 매칭
                cf_lower = company_filter.lower()
                if cf_lower not in known_companies:
                    cf_nospace = cf_lower.replace(" ", "")
                    if cf_nospace in known_companies:
                        company_filter = cf_nospace
                    else:
                        matched = next(
                            (c for c in sorted(known_companies, key=len, reverse=True)
                             if c in cf_lower or cf_lower in c
                             or c in cf_nospace or cf_nospace in c),
                            "",
                        )
                        company_filter = matched

            # 여전히 비어 있으면 질문 텍스트에서 직접 탐색 (폴백)
            if not company_filter:
                q_lower = question.lower().replace(" ", "")
                for c in sorted(known_companies, key=len, reverse=True):
                    if c in q_lower:
                        company_filter = c
                        break

        if debug:
            print(f"\n[라우팅] 질문 유형: {q_type} | k={k}, fetch_k={fetch_k}")
            print(f"[Query Rewrite] 원본: {question}")
            print(f"[Query Rewrite] 변환: {rewritten_query}")
            print(f"[Query Filter] 기업: {company_filter}")

        # Step 3: 원문 검색 (폴백)
        docs_original = self._retrieve_docs(question, k=k, fetch_k=fetch_k, company_filter=company_filter)

        # Step 4: rewrite 검색 (rewrite가 원문과 다를 때만)
        docs_rewritten = (
            self._retrieve_docs(rewritten_query, k=k, fetch_k=fetch_k, company_filter=company_filter)
            if rewritten_query and rewritten_query != question
            else []
        )

        # Step 5: 합산 + dedup. parent_id를 우선 키로, 없으면 (source, page, child_idx) 튜플로
        seen: set = set()
        merged: list = []
        for doc in docs_original + docs_rewritten:
            meta = doc.metadata or {}
            key = meta.get("parent_id") or (
                meta.get("source", ""),
                meta.get("page"),
                meta.get("child_idx") or meta.get("table_chunk_index") or 0,
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
        source_docs = enrich_with_page_tables(
            self.vector_store, merged, company_filter=company_filter, config=self.config,
        )

        # Step 6: 원본 질문으로 답변 생성
        context = self._format_docs(source_docs)

        if debug:
            print(f"\n[Dedup] 원문 {len(docs_original)}개 + rewrite {len(docs_rewritten)}개 → 합산 {len(merged)}개")
            print("\n[DEBUG] LLM에 전달되는 컨텍스트:")
            print("-" * 40)
            print(context)
            print("-" * 40)

        answer_chain = DART_PROMPT | self.llm.bind(stop=["[질문]", "\n[질문]", "[질문]\n", "<ref>"]) | StrOutputParser()
        answer = answer_chain.invoke({"context": context, "question": question})
        answer = _strip_think_blocks(answer)

        return {
            "rewritten_query": rewritten_query,
            "answer": answer.strip(),
            "sources": format_sources(source_docs),
            "source_docs": source_docs if return_source_docs else [],
            "question_type": q_type,
        }

    # ------------------------------------------------------------------
    # 재무제표 전용 검색
    # ------------------------------------------------------------------

    def query_financial_tables(self, question: str, k: int = 5) -> dict[str, Any]:
        """
        재무제표 표(table) 청크만 대상으로 검색합니다.
        수치 질문(매출, 영업이익 등)에 특화된 검색입니다.
        """
        if self.vector_store is None:
            raise RuntimeError("먼저 ingest()로 문서를 로드하세요.")

        table_docs = self.vector_store.similarity_search(
            question,
            k=k,
            filter={"element_type": "table"},
        )

        if not table_docs:
            return {
                "answer": "관련 재무제표 표를 찾지 못했습니다.",
                "sources": "",
                "source_docs": [],
            }

        context = "\n\n".join(d.page_content for d in table_docs)
        prompt = DART_PROMPT.format(context=context, question=question)
        answer = self.llm.invoke(prompt, stop=["[질문]", "\n[질문]", "[질문]\n"])
        answer = _strip_think_blocks(answer)

        return {
            "answer": answer.strip(),
            "sources": format_sources(table_docs),
            "source_docs": table_docs,
        }


# ---------------------------------------------------------------------------
# 3. CLI 간편 실행
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DART RAG 파이프라인")
    parser.add_argument("--ingest", type=str, help="수집할 PDF 파일 또는 폴더 경로")
    parser.add_argument("--query", type=str, help="질문 문자열")
    parser.add_argument("--model", type=str, default="models/Qwen3.5-9B-Q4_K_M.gguf", help="GGUF 파일 경로")
    parser.add_argument("--no-hybrid", action="store_true", help="하이브리드 모드 비활성화")
    parser.add_argument("--table-only", action="store_true", help="재무제표 표만 검색")
    parser.add_argument("--debug", action="store_true", help="LLM에 전달되는 컨텍스트 출력")
    args = parser.parse_args()

    pipeline = DartRagPipeline(
        model_path=args.model,
        use_hybrid=not args.no_hybrid,
    )

    if args.ingest:
        pipeline.ingest(args.ingest)

    if args.query:
        if args.table_only:
            result = pipeline.query_financial_tables(args.query)
        else:
            result = pipeline.query(args.query, debug=args.debug)

        print("\n" + "=" * 60)
        print("[답변]")
        print(result["answer"])
        print("\n[출처]")
        print(result["sources"])
