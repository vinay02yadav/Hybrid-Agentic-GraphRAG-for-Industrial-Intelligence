import hashlib
import logging
import os
import re
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:
    import fitz  
except ImportError:
    fitz = None
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
    Docx2txtLoader,
    CSVLoader,  
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from telemetry import log_latency, record_timing

logger = logging.getLogger(__name__)


class DocumentLoaderSplitter:
    """
    Loads URLs, PDFs, DOCX, TXT, JSON, and CSV files organically.

    Produces structure-aware chunks with metadata required by:
    - Chroma semantic retrieval
    - BM25 keyword retrieval
    - CrossEncoder reranking
    - Neo4j GraphRAG source tracing
    """

    def __init__(self, urls=None, file_paths=None, chunk_size=1000, chunk_overlap=200,
                 max_file_workers=4, max_url_workers=6, timeout_seconds=30):
        self.urls = urls or []
        self.file_paths = file_paths or []
        self.max_file_workers = max(1, min(int(max_file_workers), 16))
        self.max_url_workers = max(1, min(int(max_url_workers), 16))
        self.timeout_seconds = max(1, int(timeout_seconds))
        self.load_errors: list[dict[str, str]] = []

        # This splitter is used ONLY when one already-identified section is too large.
        # It never combines unrelated sections.
        self.section_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @log_latency
    def load_and_split(self) -> list[Document]:
        """
        Main public method used by rag_app.py to trigger parsing.
        """
        self.load_errors = []
        structured_documents = []
        structured_documents.extend(self._load_many(self.urls, self._load_url, self.max_url_workers, "url"))
        structured_documents.extend(self._load_many(self.file_paths, self._load_file, self.max_file_workers, "file"))

        if not structured_documents:
            if self.load_errors:
                summary = "; ".join(item["error"] for item in self.load_errors[:5])
                raise RuntimeError(f"No sources loaded successfully ({len(self.load_errors)} failed): {summary}")
            return []

        # Attach stable source metadata and a true raw-file hash once per logical
        # source so the synchronizer can distinguish parser output from file identity.
        grouped: dict[str, list[Document]] = {}
        for section in structured_documents:
            key=str(section.metadata.get("document_id") or section.metadata.get("source") or "unknown")
            grouped.setdefault(key,[]).append(section)
        for sections in grouped.values():
            metadata=sections[0].metadata
            source=str(metadata.get("source_file") or metadata.get("source") or "unknown")
            if os.path.isfile(source):
                with open(source,"rb") as handle:
                    file_hash=hashlib.sha256(handle.read()).hexdigest()
            else:
                file_hash=hashlib.sha256("\n\x00\n".join(doc.page_content for doc in sections).encode("utf-8")).hexdigest()
            for section in sections:
                section.metadata.update({"source_uri":source,"filename":Path(source).name or source,
                    "file_hash":file_hash,"parser_version":"document-loader-v2","chunker_version":"structure-overlap-v2"})

        chunk_started = time.perf_counter()
        chunked_documents = self._split_sections_into_chunks(structured_documents)
        record_timing("chunking", time.perf_counter() - chunk_started,
                      section_count=len(structured_documents), chunk_count=len(chunked_documents))

        logger.info(
            "Created %d metadata-rich chunks from %d structured sections.",
            len(chunked_documents),
            len(structured_documents),
        )

        return chunked_documents

    def _load_many(self, sources, loader, workers: int, kind: str) -> list[Document]:
        if not sources:
            return []
        results: dict[int, list[Document]] = {}
        started = time.perf_counter()
        failures = 0
        with ThreadPoolExecutor(max_workers=min(workers, len(sources)), thread_name_prefix=f"{kind}-loader") as pool:
            pending = {}
            for index, source in enumerate(sources):
                source_started = time.perf_counter()
                pending[pool.submit(loader, source)] = (index, source, source_started)
            for future in as_completed(pending):
                index, source, source_started = pending[future]
                try:
                    results[index] = future.result()
                    if kind == "file":
                        source_path = str(Path(str(source)).resolve())
                        for document in results[index]:
                            document.metadata["source_uri"] = source_path
                            document.metadata["source_file"] = source_path
                            document.metadata["filename"] = Path(source_path).name
                    record_timing("document_parse", time.perf_counter() - source_started,
                                  source_kind=kind, section_count=len(results[index]))
                except Exception as exc:
                    failures += 1
                    label = Path(str(source)).name if kind == "file" else (urlsplit(str(source)).hostname or "web source")
                    logger.error("Failed to load %s %s (%s)", kind, label, type(exc).__name__)
                    safe_source = label
                    self.load_errors.append({"kind": kind, "source": safe_source,
                                             "error": f"{type(exc).__name__}: source could not be loaded"})
        record_timing(f"{kind}_loading", time.perf_counter() - started,
                      source_count=len(sources), succeeded_count=len(results), failed_count=failures)
        return [document for index in sorted(results) for document in results[index]]

    # -------------------------------------------------------------------------
    # FILE LOADING ROUTER
    # -------------------------------------------------------------------------

    def _load_file(self, file_path: str) -> list[Document]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File does not exist: {file_path}")

        extension = Path(file_path).suffix.lower()

        if extension == ".pdf":
            return self._load_pdf(file_path)

        if extension == ".docx":
            return self._load_docx(file_path)
        if extension == ".doc":
            raise ValueError("Legacy .doc files are unsupported; convert to .docx, PDF, or TXT first")

        if extension in {".txt", ".md"}:
            return self._load_txt(file_path)

        if extension == ".json":
            return self._load_json(file_path)

        # --- THE FIX: ADDED CSV ROUTING ---
        if extension == ".csv":
            return self._load_csv(file_path)

        raise ValueError(
            f"Unsupported file extension '{extension}'. "
            "Supported: PDF, DOCX, TXT, MD, JSON, CSV."
        )

    # -------------------------------------------------------------------------
    # CSV / JSON / TXT / DOCX / PDF EXTRACTORS
    # -------------------------------------------------------------------------

    def _load_csv(self, file_path: str) -> list[Document]:
        logger.info("Loading CSV: %s", file_path)
        document_id = self._make_document_id(file_path)
        source_name = os.path.basename(file_path)

        # CSVLoader natively converts each row into a structured Document string
        loader = CSVLoader(file_path=file_path, encoding="utf-8-sig")
        loaded_docs = loader.load()

        sections = []
        for index, doc in enumerate(loaded_docs, start=1):
            text = self._clean_text(doc.page_content)
            if not text:
                continue

            sections.append(
                self._make_section_document(
                    text=text,
                    document_id=document_id,
                    source=source_name,
                    source_type="csv",
                    section_path=f"{source_name} > Row {index}",
                    page_number=None,
                    content_type="tabular_data",
                    section_index=index,
                )
            )

        return sections

    def _load_json(self, file_path: str) -> list[Document]:
        logger.info("Loading JSON intelligently: %s", file_path)

        document_id = self._make_document_id(file_path)
        source_name = os.path.basename(file_path)
        sections = []

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            items = []
            # STRATEGY 1: Flat list of objects
            if isinstance(data, list):
                items = data
            # STRATEGY 2: Dictionary containing lists (like an SOP Library or Asset Register)
            elif isinstance(data, dict):
                for key, value in data.items():
                    if (
                        isinstance(value, list)
                        and len(value) > 0
                        and isinstance(value[0], dict)
                    ):
                        items.extend(value)
                # Fallback if no lists exist
                if not items:
                    items = [data]

            for index, item in enumerate(items, start=1):
                sections.append(
                    self._make_section_document(
                        text=json.dumps(item),  # Preserve pure JSON formatting
                        document_id=document_id,
                        source=source_name,
                        source_type="json",
                        section_path=f"{source_name} > Entity {index}",
                        page_number=None,
                        content_type="structured_data",
                        section_index=index,
                    )
                )
        except Exception as e:
            raise ValueError(f"Failed to parse JSON file {Path(file_path).name}: {e}") from e

        return sections

    def _load_txt(self, file_path: str) -> list[Document]:
        logger.info("Loading TXT/MD: %s", file_path)

        document_id = self._make_document_id(file_path)
        source_name = os.path.basename(file_path)

        loader = TextLoader(file_path, encoding="utf-8")
        loaded_docs = loader.load()

        sections = []
        for index, doc in enumerate(loaded_docs, start=1):
            text = self._clean_text(doc.page_content)
            if not text:
                continue

            sections.append(
                self._make_section_document(
                    text=text,
                    document_id=document_id,
                    source=source_name,
                    source_type="txt",
                    section_path=f"{source_name} > Text Content",
                    page_number=None,
                    content_type="document_text",
                    section_index=index,
                )
            )

        return sections

    def _load_docx(self, file_path: str) -> list[Document]:
        logger.info("Loading DOCX/DOC: %s", file_path)

        document_id = self._make_document_id(file_path)
        source_name = os.path.basename(file_path)

        loader = Docx2txtLoader(file_path)
        loaded_docs = loader.load()

        sections = []
        for index, doc in enumerate(loaded_docs, start=1):
            text = self._clean_text(doc.page_content)
            if not text:
                continue

            sections.append(
                self._make_section_document(
                    text=text,
                    document_id=document_id,
                    source=source_name,
                    source_type="docx",
                    section_path=f"{source_name} > Document Content",
                    page_number=None,
                    content_type="document_text",
                    section_index=index,
                )
            )

        return sections

    def _load_pdf(self, file_path: str) -> list[Document]:
        logger.info("Loading PDF with PyMuPDF: %s", file_path)
        if fitz is None:
            raise RuntimeError("PDF parsing requires the configured PyMuPDF dependency")

        document_id = self._make_document_id(file_path)
        source_name = os.path.basename(file_path)
        pdf = fitz.open(file_path)

        sections = []
        try:
            for page_index, page in enumerate(pdf):
                page_text = self._clean_text(page.get_text("text"))

                if not page_text:
                    logger.warning(
                        "PDF page %d has no extractable native text: %s",
                        page_index + 1,
                        source_name,
                    )
                    continue

                page_heading = self._infer_pdf_page_heading(page_text)

                sections.append(
                    self._make_section_document(
                        text=page_text,
                        document_id=document_id,
                        source=source_name,
                        source_type="pdf",
                        section_path=f"{source_name} > {page_heading}",
                        page_number=page_index + 1,
                        content_type="page_text",
                        section_index=page_index + 1,
                    )
                )
        finally:
            pdf.close()

        if not sections:
            raise ValueError(
                "No readable text was extracted from this PDF. "
                "Scanned PDFs require OCR support, which is not included in this "
                "structure-aware loader yet."
            )

        return sections

    # -------------------------------------------------------------------------
    # URL LOADING
    # -------------------------------------------------------------------------

    def _load_url(self, url: str) -> list[Document]:
        import requests

        logger.info("Loading URL: %s", url)

        response = requests.get(
            url,
            timeout=self.timeout_seconds,
            headers={
                "User-Agent": (
                    "CorrectiveRAG/1.0 (document retrieval and GraphRAG indexing)"
                )
            },
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "lxml")

        for tag in soup(
            [
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "aside",
                "noscript",
                "svg",
                "form",
            ]
        ):
            tag.decompose()

        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.find(id="mw-content-text")
            or soup.body
        )

        if main_content is None:
            raise ValueError("No readable HTML body found.")

        document_id = self._make_document_id(url)
        page_title = self._clean_text(
            soup.title.get_text(" ", strip=True) if soup.title else ""
        )

        sections = []
        heading_stack: list[str] = []
        current_parts: list[str] = []
        current_content_type = "paragraph"
        section_number = 0

        allowed_tags = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table"}

        for element in main_content.find_all(list(allowed_tags)):
            tag_name = element.name.lower()
            text = self._extract_element_text(element)

            if not text:
                continue

            if tag_name.startswith("h"):
                if current_parts:
                    section_number += 1
                    sections.append(
                        self._make_section_document(
                            text="\n\n".join(current_parts),
                            document_id=document_id,
                            source=url,
                            source_type="url",
                            section_path=self._section_path(page_title, heading_stack),
                            page_number=None,
                            content_type=current_content_type,
                            section_index=section_number,
                        )
                    )
                    current_parts = []

                heading_level = int(tag_name[1])
                heading_stack = heading_stack[: heading_level - 1]
                heading_stack.append(text)
                current_content_type = "paragraph"

            else:
                if tag_name == "table":
                    current_content_type = "table"
                elif tag_name == "li" and current_content_type != "table":
                    current_content_type = "list"
                elif current_content_type not in {"table", "list"}:
                    current_content_type = "paragraph"

                current_parts.append(text)

        if current_parts:
            section_number += 1
            sections.append(
                self._make_section_document(
                    text="\n\n".join(current_parts),
                    document_id=document_id,
                    source=url,
                    source_type="url",
                    section_path=self._section_path(page_title, heading_stack),
                    page_number=None,
                    content_type=current_content_type,
                    section_index=section_number,
                )
            )

        if not sections:
            fallback_text = self._clean_text(main_content.get_text("\n", strip=True))
            if fallback_text:
                sections.append(
                    self._make_section_document(
                        text=fallback_text,
                        document_id=document_id,
                        source=url,
                        source_type="url",
                        section_path=page_title or "Untitled Web Page",
                        page_number=None,
                        content_type="paragraph",
                        section_index=1,
                    )
                )

        return sections

    # -------------------------------------------------------------------------
    # CHUNKING & METADATA HELPERS
    # -------------------------------------------------------------------------

    def _split_sections_into_chunks(
        self,
        section_documents: list[Document],
    ) -> list[Document]:
        final_chunks = []
        global_chunk_id = 0

        for section_document in section_documents:
            section_text = section_document.page_content.strip()

            if not section_text:
                continue

            child_chunks = self.section_splitter.split_text(section_text)
            search_from = 0

            for chunk_index, chunk_text in enumerate(child_chunks):
                metadata = dict(section_document.metadata)

                # Preserve section-local character ranges so later direct chunk edits
                # can identify which overlapping windows actually intersect a change.
                offset = section_text.find(chunk_text.strip(), search_from)
                if offset < 0:
                    offset = section_text.find(chunk_text.strip())
                if offset < 0:
                    offset = 0
                metadata["start_char"] = offset
                metadata["end_char"] = offset + len(chunk_text.strip())
                search_from = max(offset + 1, metadata["end_char"] - self.section_splitter._chunk_overlap)

                metadata["chunk_index_in_section"] = chunk_index
                metadata["global_chunk_id"] = global_chunk_id
                metadata["chunk_id"] = self._make_chunk_id(
                    document_id=metadata["document_id"],
                    section_index=metadata["section_index"],
                    chunk_index=chunk_index,
                )

                metadata = {
                    key: value for key, value in metadata.items() if value is not None
                }

                final_chunks.append(
                    Document(
                        page_content=chunk_text.strip(),
                        metadata=metadata,
                    )
                )

                global_chunk_id += 1

        return final_chunks

    def _make_section_document(
        self,
        text: str,
        document_id: str,
        source: str,
        source_type: str,
        section_path: str,
        page_number: int | None,
        content_type: str,
        section_index: int,
    ) -> Document:
        metadata: dict[str, Any] = {
            "document_id": document_id,
            "source": source,
            "source_file": source,  # compatibility with existing project code
            "source_type": source_type,
            "page_number": page_number,
            "document_section_or_page": page_number or section_index,
            "section_path": section_path,
            "section_index": section_index,
            "content_type": content_type,
        }

        return Document(page_content=text, metadata=metadata)

    @staticmethod
    def _make_document_id(source: str) -> str:
        normalized_source = (
            os.path.abspath(source) if os.path.exists(source) else source
        )
        digest = hashlib.sha256(normalized_source.encode("utf-8")).hexdigest()[:16]
        return f"doc_{digest}"

    @staticmethod
    def _make_chunk_id(
        document_id: str,
        section_index: int,
        chunk_index: int,
    ) -> str:
        return f"{document_id}_section_{section_index}_chunk_{chunk_index}"

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _extract_element_text(element) -> str:
        if element.name == "table":
            rows = []
            for row in element.find_all("tr"):
                cells = [
                    cell.get_text(" ", strip=True)
                    for cell in row.find_all(["th", "td"])
                ]
                if cells:
                    rows.append(" | ".join(cells))
            return "\n".join(rows)

        if element.name == "li":
            return f"- {element.get_text(' ', strip=True)}"

        return element.get_text(" ", strip=True)

    @staticmethod
    def _section_path(page_title: str, heading_stack: list[str]) -> str:
        parts = [part for part in [page_title, *heading_stack] if part]
        return " > ".join(parts) if parts else "Untitled Section"

    @staticmethod
    def _infer_pdf_page_heading(page_text: str) -> str:
        first_lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        if not first_lines:
            return "Untitled Page"
        candidate = first_lines[0]
        if len(candidate) > 120:
            return "Page Content"
        return candidate
