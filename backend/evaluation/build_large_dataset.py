"""Build a larger evaluation set from public benchmarks, in the same .jsonl format as datasets/.

    python -m backend.evaluation.build_large_dataset

Sources: BEIR SciFact (retrieval), 20 Newsgroups (classification + clustering),
STS-B (similarity), SQuAD v1.1 (RAG). Everything goes into ONE corpus so the existing
runner works unchanged. Output: backend/evaluation/datasets_large/
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).parent / "datasets_large"
SEED = 42
N_SCIFACT_QUERIES = 150
N_SCIFACT_DISTRACTORS = 800
N_NG_PER_CLASS = 80
N_STSB_PAIRS = 150
N_SQUAD = 150

# Classifier labels for 20NG (the classifier embeds "name: description").
NG_CATEGORIES = {
    "sci.space": "Space exploration, NASA, rockets, orbits and astronomy",
    "sci.med": "Medicine, diseases, treatments, doctors and health",
    "comp.graphics": "Computer graphics, image formats, rendering and visualization software",
    "rec.sport.hockey": "Ice hockey teams, players, games and NHL news",
    "talk.politics.guns": "Gun control, firearms laws and the politics of weapons",
    "rec.autos": "Cars, engines, repairs and automobile buying advice",
}


def _write(name: str, rows: list[dict]) -> None:
    (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(exist_ok=True)
    corpus: list[dict] = []

    def add(doc_id: str, text: str, category: str, cluster: str) -> None:
        corpus.append(
            {"doc_id": doc_id, "filename": f"{doc_id}.txt", "category": category, "cluster": cluster, "text": text}
        )

    # --- SciFact: retrieval ---
    docs = {r["_id"]: r for r in load_dataset("BeIR/scifact", "corpus")["corpus"]}
    queries = {r["_id"]: r["text"] for r in load_dataset("BeIR/scifact", "queries")["queries"]}
    rel: dict[str, list[str]] = {}
    for r in load_dataset("BeIR/scifact-qrels")["test"]:
        if r["score"] > 0:
            rel.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
    qids = sorted(q for q in rel if q in queries)
    rng.shuffle(qids)
    qids = qids[:N_SCIFACT_QUERIES]
    keep = {d for q in qids for d in rel[q] if d in docs}
    others = sorted(set(docs) - keep)
    rng.shuffle(others)
    keep |= set(others[:N_SCIFACT_DISTRACTORS])
    for d in sorted(keep):
        add(f"SCI-{d}", f"{docs[d]['title']}. {docs[d]['text']}", "Research & Analysis", "scientific-papers")
    retrieval = [
        {"query": queries[q], "relevant_doc_ids": [f"SCI-{d}" for d in rel[q] if d in docs]} for q in qids
    ]

    # --- 20 Newsgroups: classification + clustering ---
    ng = load_dataset("SetFit/20_newsgroups")["train"]
    per: dict[str, int] = {}
    classification = []
    for i, r in enumerate(ng):
        lab = r["label_text"]
        if lab not in NG_CATEGORIES or per.get(lab, 0) >= N_NG_PER_CLASS or len(r["text"].split()) < 30:
            continue
        per[lab] = per.get(lab, 0) + 1
        did = f"NG-{i}"
        add(did, r["text"], lab, lab)
        classification.append({"doc_id": did, "expected_category": lab})

    # --- STS-B: similarity (each sentence becomes a tiny doc) ---
    stsb = list(load_dataset("sentence-transformers/stsb")["test"])
    rng.shuffle(stsb)
    similarity = []
    for i, r in enumerate(stsb[:N_STSB_PAIRS]):
        a, b = f"STS-{i}a", f"STS-{i}b"
        add(a, r["sentence1"], "General", "sts-sentences")
        add(b, r["sentence2"], "General", "sts-sentences")
        similarity.append({"doc_a_id": a, "doc_b_id": b, "human_score": round(r["score"], 3)})

    # --- SQuAD: RAG (one context per question, no repeats) ---
    squad = list(load_dataset("rajpurkar/squad", split="validation"))
    rng.shuffle(squad)
    seen: set[str] = set()
    rag = []
    for r in squad:
        if r["context"] in seen:
            continue
        seen.add(r["context"])
        did = f"SQ-{r['id']}"
        add(did, r["context"], "Research & Analysis", "wikipedia")
        rag.append({"query": r["question"], "expected_answer": r["answers"]["text"][0], "expected_doc_ids": [did]})
        if len(rag) >= N_SQUAD:
            break

    _write("corpus.jsonl", corpus)
    _write("retrieval.jsonl", retrieval)
    _write("classification.jsonl", classification)
    _write("similarity.jsonl", similarity)
    _write("rag_questions.jsonl", rag)
    (OUT / "categories.json").write_text(json.dumps(NG_CATEGORIES, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
