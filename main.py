import sys

from dotenv import load_dotenv

load_dotenv()

from core.errors import ClipSageError
from core.logging_config import get_logger
from engine import analyze_media, ask_question_with_sources

logger = get_logger("cli")


def main() -> None:
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip().lower() or "english"

    try:
        result = analyze_media(source, language=language)
    except ClipSageError as exc:
        print(f"\nError: {exc}")
        sys.exit(1)
    except Exception:
        logger.exception("Unexpected error in CLI pipeline")
        print("\nUnexpected error occurred. Check the logs above.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print(f"Title: {result['title']}")
    print(f"\nSummary:\n{result['summary']}")
    print(f"\nAction Items:\n{result['action_items']}")
    print(f"\nKey Decisions:\n{result['key_decisions']}")
    print(f"\nOpen Questions:\n{result['open_questions']}")
    print("=" * 60)

    print("\nClipSage — Ask your videos anything (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    source_url = result.get("source") if result.get("source_type") == "youtube" else None
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not question:
            continue
        try:
            response = ask_question_with_sources(rag_chain, question, source_url=source_url)
            print(f"\nClipSage: {response['answer']}")
            if response["sources"]:
                print("Sources:")
                for src in response["sources"]:
                    suffix = f" ({src['url']})" if src.get("url") else ""
                    print(f"  - [{src['label']}]{suffix}")
            print()
        except ClipSageError as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    main()
