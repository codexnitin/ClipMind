"""Structured note extraction: action items, key decisions, and open questions."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.errors import ValidationError
from core.summarizer import get_llm, invoke_llm


def _build_extraction_chain(system_prompt: str):
    llm = get_llm(temperature=0.2)
    return (
        ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )


def _require_transcript(transcript: str) -> str:
    cleaned = (transcript or "").strip()
    if not cleaned:
        raise ValidationError("Transcript is empty — cannot extract notes.")
    return cleaned


def extract_action_items(transcript: str) -> str:
    """Extract action items with task, owner, and deadline."""
    cleaned = _require_transcript(transcript)
    chain = _build_extraction_chain(
        "You are an expert analyst. From the transcript, extract all action items. "
        "For each item include:\n"
        "- Task description\n"
        "- Owner (or 'Not specified')\n"
        "- Deadline (or 'Not specified')\n\n"
        "Format as a numbered list. If none are found, reply 'No action items found.'"
    )
    return invoke_llm(chain, {"text": cleaned}, action="action item extraction")


def extract_key_decisions(transcript: str) -> str:
    """Extract key decisions made during the video or meeting."""
    cleaned = _require_transcript(transcript)
    chain = _build_extraction_chain(
        "You are an expert analyst. From the transcript, extract all key decisions made. "
        "Format as a numbered list. If none are found, reply 'No key decisions found.'"
    )
    return invoke_llm(chain, {"text": cleaned}, action="key decision extraction")


def extract_questions(transcript: str) -> str:
    """Extract unresolved questions or topics needing follow-up."""
    cleaned = _require_transcript(transcript)
    chain = _build_extraction_chain(
        "From the transcript, extract all unresolved questions or open follow-up items. "
        "Format as a numbered list. If none are found, reply 'No open questions found.'"
    )
    return invoke_llm(chain, {"text": cleaned}, action="open question extraction")
