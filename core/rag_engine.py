"""LCEL RAG chain over timestamped video transcript chunks stored in Chroma."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.config import get_max_chat_question_chars
from core.errors import ValidationError
from core.logging_config import get_logger
from core.summarizer import get_llm, invoke_llm
from core.timestamps import build_youtube_timestamp_url, format_timestamp
from core.vector_store import (
    DEFAULT_COLLECTION,
    build_vector_store,
    get_retriever,
    load_vector_store,
)

logger = get_logger("rag")

RAG_SYSTEM_PROMPT = """You are ClipSage, a helpful video assistant. Answer the user's question
using ONLY the timestamped transcript excerpts below.

If the answer is not present in the context, reply:
"I could not find this information in the video transcript."

Be concise and accurate. When citing a specific point, include its timestamp (for example [01:25]).

Transcript context:
{context}"""


def format_docs(docs) -> str:
    """Format retrieved documents with timestamp prefixes when metadata is present."""
    parts: list[str] = []
    for doc in docs:
        start = doc.metadata.get("start_seconds")
        if start is not None:
            parts.append(f"[{format_timestamp(float(start))}] {doc.page_content}")
        else:
            parts.append(doc.page_content)
    return "\n\n".join(parts)


def extract_sources(docs, source_url: str | None = None) -> list[dict]:
    """Convert retrieved Chroma documents into deduplicated, sorted timestamp sources."""
    sources: list[dict] = []
    seen: set[tuple] = set()

    for doc in docs:
        meta = doc.metadata or {}
        start = meta.get("start_seconds")
        end = meta.get("end_seconds")
        excerpt = doc.page_content.strip()
        if len(excerpt) > 180:
            excerpt = excerpt[:177].rstrip() + "..."

        start_val = float(start) if start is not None else None
        end_val = float(end) if end is not None else None
        dedupe_key = (
            int(start_val) if start_val is not None else None,
            excerpt[:60],
        )
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        sources.append(
            {
                "label": format_timestamp(start_val) if start_val is not None else f"Chunk {meta.get('chunk_index', '?')}",
                "start_seconds": start_val,
                "end_seconds": end_val,
                "excerpt": excerpt,
                "url": build_youtube_timestamp_url(source_url, start_val),
            }
        )

    sources.sort(key=lambda item: (item["start_seconds"] is None, item["start_seconds"] or 0.0))
    return sources


def validate_question(question: str) -> str:
    """Ensure chat questions are non-empty and within the configured length limit."""
    cleaned = (question or "").strip()
    if not cleaned:
        raise ValidationError("Please enter a question.")

    max_chars = get_max_chat_question_chars()
    if len(cleaned) > max_chars:
        raise ValidationError(
            f"Question is {len(cleaned)} characters long (limit: {max_chars})."
        )
    return cleaned


class ClipSageRAGChain:
    """Simple bundle holding the retriever and LCEL answer chain so sources are returned once."""

    def __init__(self, retriever, answer_chain):
        self.retriever = retriever
        self.answer_chain = answer_chain

    def invoke_with_sources(self, question: str, source_url: str | None = None) -> dict:
        docs = self.retriever.invoke(question)
        context = format_docs(docs)
        answer = invoke_llm(
            self.answer_chain,
            {"context": context, "question": question},
            action="RAG chat",
        )
        return {
            "answer": answer,
            "sources": extract_sources(docs, source_url=source_url),
        }

    def invoke(self, question: str) -> str:
        return self.invoke_with_sources(question)["answer"]


def _assemble_chain(retriever) -> ClipSageRAGChain:
    llm = get_llm(temperature=0.3)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    answer_chain = prompt | llm | StrOutputParser()
    return ClipSageRAGChain(retriever=retriever, answer_chain=answer_chain)


def build_rag_chain(
    transcript: str,
    collection_name: str = DEFAULT_COLLECTION,
    segments: list[dict] | None = None,
) -> ClipSageRAGChain:
    """Index the transcript (with optional timestamps) in Chroma and return a RAG chain."""
    vector_store = build_vector_store(
        transcript,
        collection_name=collection_name,
        segments=segments,
    )
    retriever = get_retriever(vector_store, k=4)
    return _assemble_chain(retriever)


def load_rag_chain(collection_name: str = DEFAULT_COLLECTION) -> ClipSageRAGChain:
    """Build a RAG chain from an existing Chroma collection."""
    vector_store = load_vector_store(collection_name=collection_name)
    retriever = get_retriever(vector_store, k=4)
    return _assemble_chain(retriever)


def ask_question_with_sources(
    rag_chain,
    question: str,
    source_url: str | None = None,
) -> dict:
    """Validate and answer a question, returning both the answer and cited timestamp sources."""
    cleaned = validate_question(question)
    logger.info("Answering RAG question (%d chars)", len(cleaned))
    if hasattr(rag_chain, "invoke_with_sources"):
        return rag_chain.invoke_with_sources(cleaned, source_url=source_url)
    return {
        "answer": invoke_llm(rag_chain, cleaned, action="RAG chat"),
        "sources": [],
    }


def ask_question(rag_chain, question: str) -> str:
    """Validate and answer a question, returning only the answer text."""
    return ask_question_with_sources(rag_chain, question)["answer"]
