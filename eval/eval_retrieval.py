"""Small RAG retrieval evaluation script for ClipMind.

Measures Hit@1, Hit@3, Hit@4, and Mean Reciprocal Rank (MRR) against
`eval/retrieval_eval_set.json` using the real `all-MiniLM-L6-v2` + Chroma retriever.

Usage:
    python eval/eval_retrieval.py                  # Run full embedding retrieval eval
    python eval/eval_retrieval.py --check-dataset  # Validate eval set offline (no embeddings)
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.timestamps import chunk_segments

DEFAULT_EVAL_PATH = Path(__file__).resolve().parent / "retrieval_eval_set.json"


def load_eval_set(path: Path = DEFAULT_EVAL_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not data.get("segments") or not data.get("questions"):
        raise ValueError("Eval dataset must contain non-empty 'segments' and 'questions'.")
    return data


def validate_dataset(data: dict) -> None:
    """Verify every expected keyword appears in at least one chunked segment."""
    chunks = chunk_segments(data["segments"], max_chars=500, overlap_segments=1)
    if not chunks:
        raise ValueError("No chunks produced from eval segments.")

    for idx, item in enumerate(data["questions"], start=1):
        keyword = item["expected_keyword"].lower()
        found = any(keyword in chunk["text"].lower() for chunk in chunks)
        if not found:
            raise ValueError(
                f"Question #{idx} keyword {item['expected_keyword']!r} not found in any chunk."
            )

    print(
        f"Dataset valid: {len(data['segments'])} segment(s) -> "
        f"{len(chunks)} chunk(s), {len(data['questions'])} question(s)."
    )


def evaluate_retrieval(data: dict, k: int = 4) -> dict:
    """Index the eval transcript in a temp Chroma collection and compute Hit@k & MRR."""
    from core.vector_store import build_vector_store, get_retriever

    chroma_dir = tempfile.mkdtemp(prefix="clipmind_eval_")
    collection_name = "clipmind_retrieval_eval"

    vector_store = build_vector_store(
        transcript="",
        collection_name=collection_name,
        segments=data["segments"],
        persist_directory=chroma_dir,
    )
    retriever = get_retriever(vector_store, k=k)

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_k = 0
    reciprocal_ranks: list[float] = []

    print(f"\nEvaluating {len(data['questions'])} questions (top k={k}):")
    for idx, item in enumerate(data["questions"], start=1):
        question = item["question"]
        keyword = item["expected_keyword"].lower()
        docs = retriever.invoke(question)

        rank = None
        for pos, doc in enumerate(docs, start=1):
            if keyword in doc.page_content.lower():
                rank = pos
                break

        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        if rank is not None and rank <= k:
            hits_at_k += 1
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)

        status = f"HIT@{rank}" if rank is not None else "MISS"
        print(f"  [{idx}] {status:<6} | {question}")

    total = len(data["questions"])
    metrics = {
        "total": total,
        "hit_at_1": round(hits_at_1 / total, 3),
        "hit_at_3": round(hits_at_3 / total, 3),
        f"hit_at_{k}": round(hits_at_k / total, 3),
        "mrr": round(sum(reciprocal_ranks) / total, 3),
    }

    print("\nSummary:")
    print(f"  Hit@1 : {hits_at_1}/{total} ({metrics['hit_at_1']:.3f})")
    print(f"  Hit@3 : {hits_at_3}/{total} ({metrics['hit_at_3']:.3f})")
    print(f"  Hit@{k} : {hits_at_k}/{total} ({metrics[f'hit_at_{k}']:.3f})")
    print(f"  MRR   : {metrics['mrr']:.3f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ClipMind RAG retrieval quality.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument(
        "--check-dataset",
        action="store_true",
        help="Validate dataset schema and chunking without loading embedding models.",
    )
    args = parser.parse_args()

    data = load_eval_set(args.dataset)
    validate_dataset(data)
    if args.check_dataset:
        return

    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    evaluate_retrieval(data, k=args.k)


if __name__ == "__main__":
    main()
