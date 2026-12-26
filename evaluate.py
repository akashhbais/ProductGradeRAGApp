import json

from data_loader import embed_texts
from vector_db import QdrantStorage

TOP_K = 5


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def main():
    with open("eval_set.json", encoding="utf-8") as f:
        cases = json.load(f)
    store = QdrantStorage()
    vectors = embed_texts([c["question"] for c in cases])

    for mode in ("dense", "hybrid", "rerank"):
        hits, reciprocal = 0, 0.0
        for case, vector in zip(cases, vectors):
            contexts = store.search(case["question"], vector, TOP_K, mode)["contexts"]
            expected = normalize(case["expected"])
            rank = next((n for n, c in enumerate(contexts, 1) if expected in normalize(c)), None)
            if rank:
                hits += 1
                reciprocal += 1 / rank
        print(f"{mode:7} hit@{TOP_K}: {hits / len(cases):.0%}   MRR: {reciprocal / len(cases):.2f}")


if __name__ == "__main__":
    main()
