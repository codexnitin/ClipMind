from core.exporter import export_markdown, export_pdf, make_export_filename

SAMPLE_RESULT = {
    "title": "Q4 Sprint Review: Launch & Metrics!",
    "source": "https://www.youtube.com/watch?v=demo123",
    "language": "english",
    "created_at": "2026-12-25T17:30:00+00:00",
    "summary": "\u2022 Shipped **new dashboard** \u2014 faster onboarding\u2026\n\u2022 Feedback: \u201cgreat!\u201d",
    "action_items": "1. Update docs \u2014 Owner: Alice \u2014 Deadline: Friday",
    "key_decisions": "1. Move database to PostgreSQL \u2192 Q1.",
    "open_questions": "1. Support Hindi exports? \u0928\u092e\u0938\u094d\u0924\u0947 \U0001f680",
    "transcript": "\n".join(f"[00:{i:02d}] Segment {i}: export test." for i in range(60)),
}


def test_make_export_filename():
    assert make_export_filename(SAMPLE_RESULT["title"], "md") == "q4-sprint-review-launch-metrics.md"
    assert make_export_filename("!!!", ".pdf") == "clipmind-notes.pdf"


def test_export_markdown_with_and_without_transcript():
    full = export_markdown(SAMPLE_RESULT, include_transcript=True)
    assert "# Q4 Sprint Review: Launch & Metrics!" in full
    assert "Ask your videos anything" in full
    assert "## Summary" in full
    assert "## Action Items" in full
    assert "## Key Decisions" in full
    assert "## Open Questions" in full
    assert "## Transcript" in full

    notes_only = export_markdown(SAMPLE_RESULT, include_transcript=False)
    assert "## Transcript" not in notes_only


def test_export_pdf_handles_unicode_and_multipage():
    full_pdf = export_pdf(SAMPLE_RESULT, include_transcript=True)
    notes_pdf = export_pdf(SAMPLE_RESULT, include_transcript=False)

    assert isinstance(full_pdf, bytes)
    assert full_pdf.startswith(b"%PDF-")
    assert b"%%EOF" in full_pdf[-1024:]
    assert notes_pdf.startswith(b"%PDF-")
    assert len(notes_pdf) < len(full_pdf)
