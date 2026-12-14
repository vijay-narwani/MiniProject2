
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from rank_bm25 import BM25Okapi
from functools import lru_cache
import numpy as np

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
MAX_CHUNK_SIZE    = 1000 # characters
OPENING_SECTION   = "Opening" 

openai = OpenAI()
QDRANT_PATH = Path(__file__).parent / "qdrant_data"
qdrant = QdrantClient(path=str(QDRANT_PATH))

#qdrant = QdrantClient(
#    url=os.environ["QDRANT_URL"],
#    api_key=os.environ.get("QDRANT_API_KEY"),
#)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    
    #Read every .txt file in the corpus directory. Return the list of doc dicts
    
    docs = []
    for path in sorted(corpus_dir.glob("*.txt")):
        content = path.read_text(encoding="utf-8")
        
        title = next(line.strip() for line in content.splitlines() if line.strip())
        
        docs.append({"source": path.name, "title": title, "text": content})
    return docs

docs = load_corpus(CORPUS_DIR)

#Testing
"""print("Total documents:", len(docs))
for doc in docs:
    print(doc["source"], ":", doc["title"])
"""

# ─── Step 2: Chunk each document ────────────────────────────────────────

def chunk_recursive(text: str, target: int = TARGET_CHUNK_SIZE,
                    max_size: int = MAX_CHUNK_SIZE) -> list[str]:

    """ Split at section → paragraph → sentence boundaries.
    
    Guarantees: every chunk is ≤ max_size characters.
    If a block can't be split further and still exceeds max_size,
    it is hard-split at max_size as a last resort 
    """
    
    separators = ["\n\n", "\n", ". ", " "]
    chunks: list[str] = []

    def _split(text: str, sep_idx: int = 0) -> None:
        if len(text) <= target:
            if text.strip():
                chunks.append(text.strip())
            return

        sep = separators[min(sep_idx, len(separators) - 1)]
        current = ""
        for part in text.split(sep):
            candidate = current + sep + part if current else part
            if len(candidate) > target and current:
                _flush(current, sep_idx)
                current = part
            else:
                current = candidate
        if current.strip():
            _flush(current, sep_idx)

    def _flush(piece: str, sep_idx: int) -> None:
        """Emit a piece, splitting it further only if it exceeds max_size."""
        if len(piece) <= max_size:
            chunks.append(piece.strip())
        elif sep_idx < len(separators) - 1:
            _split(piece, sep_idx + 1)
        else:
            _hard_split(piece)

    def _hard_split(text: str) -> None:
        """Last resort: cut at max_size boundaries."""
        for start in range(0, len(text), max_size):
            piece = text[start:start + max_size].strip()
            if piece:
                chunks.append(piece)

    _split(text)
    return chunks


def _is_section_header(block: str) -> bool:
    """A header is a short single line with no terminal punctuation."""
    return "\n" not in block and len(block) < 80 and not block.endswith((".", "!", "?", '"', ":"))


def _group_by_section(text: str) -> list[tuple[str, str]]:
    """Return (section name, section body) pairs, in story order.

    The stories are laid out as: title, then blocks separated by blank lines,
    where short lines without terminal punctuation are section headers. Text
    before the first header is labelled OPENING_SECTION.
    """
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    sections: list[tuple[str, list[str]]] = [(OPENING_SECTION, [])]
    
    for block in blocks[1:]:  # blocks[0] is the story title
        if _is_section_header(block):
            sections.append((block, []))
        else:
            sections[-1][1].append(block)
    return [(name, "\n\n".join(paras)) for name, paras in sections if paras]    


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into section-aware recursive chunks.
    Each chunk retains source, title and section metadata.
    """
    chunks = []

    for section, body in _group_by_section(doc["text"]):
        for piece in chunk_recursive(body):
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "chunk_index": len(chunks),
                "text": piece,
            })

    return chunks


#Testing
"""all_chunks = []

for doc in docs:
    chunks = chunk_document(doc)
    all_chunks.extend(chunks)

print("Documents:", len(docs))
print("Total chunks:", len(all_chunks))
print("Maximum chunk size:", max(len(c["text"]) for c in all_chunks))
print("Minimum chunk size:", min(len(c["text"]) for c in all_chunks))

for chunk in all_chunks[:5]:
    print("\n", chunk["source"], "|", chunk["section"])
    print("Length:", len(chunk["text"]))
    print(chunk["text"][:150])

"""


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors.
    """

    response = openai.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return [item.embedding for item in response.data]

#Testing
"""
sample_texts = ["Sherlock Holmes was a famous detective.","Dr Watson was his companion."]

vectors = embed_texts(sample_texts)
print("Number of vectors:", len(vectors))
print("Vector dimensions:", len(vectors[0]))
print("First 5 values:", vectors[0][:5])   
"""


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    #Create (or recreate) the Qdrant collection.

    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )

#Testing
"""setup_collection()

print("Collection created successfully!")
print(qdrant.get_collection(COLLECTION_NAME))
"""

# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    #Embed every chunk and upsert into Qdrant.
    
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector, payload=chunk)
        for chunk, vector in zip(chunks, vectors)
    ]
    qdrant.upsert(COLLECTION_NAME, points=points)
    print(f"  {len(points)} points stored in '{COLLECTION_NAME}' at {QDRANT_PATH}")

#Testing
"""setup_collection()
ingest_chunks(all_chunks)

info = qdrant.get_collection(COLLECTION_NAME)

print("Vectors stored:", info.points_count)
"""

# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    #Retrieve top-k chunks for a query.

    query_vector = embed_texts([query])[0]
    hits = qdrant.query_points(COLLECTION_NAME, query=query_vector, limit=k, with_payload=True)
    return [{**hit.payload, "score": hit.score} for hit in hits.points]


#Testing
"""results = retrieve(
    "How did Holmes solve the Red-Headed League mystery?",
    k=3
)

for i, chunk in enumerate(results, 1):
    print(f"\nResult {i}")
    print("Source:", chunk["source"])
    print("Section:", chunk["section"])
    print("Score:", round(chunk["score"], 4))
    print("Text:", chunk["text"][:250])
"""


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    #End-to-end: retrieve, format context, call LLM, return result.

    #Retrieve top-K, build grounded prompt, generate answer with citations."""
    t0 = time.perf_counter()

    # 1. Retrieve
    top = retrieve(question, k=k)

    # 2. Format context — each excerpt labelled with its story + section
    context = "\n\n".join(
        f"[Source: {row['title']} — {row['section']}]\n{row['text']}"
        for row in top
    )

    # 3. SYSTEM: trusted instructions only (SYSTEM_PROMPT)
    #    USER: retrieved context (untrusted data) + question
    user = f"<retrieved_context>\n{context}\n</retrieved_context>\n\nQuestion: {question}"

    # 4. Call the LLM (temperature 0, same context, same answer)
    resp = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user}],
    )

    # 5. Citations — one per story + section, in retrieval order
    citations = []
    for row in top:
        cite = {"source": row["source"], "title": row["title"], "section": row["section"]}
        if cite not in citations:
            citations.append(cite)

    return {
        "question": question,
        "answer": resp.choices[0].message.content or "",
        "citations": citations,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }

# ─── Stretch: hybrid (BM25 + RRF) + cross-encoder rerank ─────────────

TOKEN_RE = re.compile(r"[a-z0-9]+")
def tokenize(text): return TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=1)
def bm25_index():
    #Build the BM25 index over the same chunks that ingest stored in Qdrant.

    all_chunks = [c for doc in load_corpus(CORPUS_DIR) for c in chunk_document(doc)]
    tokenized = [tokenize(c["text"]) for c in all_chunks]
    bm25 = BM25Okapi(tokenized)
    return all_chunks, bm25


def hybrid_retrieve(query, k_each=10, k_final=5, rrf_k=60):
    #BM25 + Dense, fused by RRF
    
    all_chunks, bm25 = bm25_index()
    position = {(c["source"], c["chunk_index"]): i for i, c in enumerate(all_chunks)}

    # Dense top-K 
    dense = qdrant.query_points(COLLECTION_NAME, query=embed_texts([query])[0], limit=k_each)
    dense_ids = [position[(h.payload["source"], h.payload["chunk_index"])] for h in dense.points]

    # BM25 top-K
    scores = bm25.get_scores(tokenize(query))
    bm25_ids = np.argsort(scores)[::-1][:k_each].tolist()

    # RRF fusion
    rrf = {}
    for rank, idx in enumerate(dense_ids):
        rrf[idx] = rrf.get(idx, 0) + 1 / (rrf_k + rank)
    for rank, idx in enumerate(bm25_ids):
        rrf[idx] = rrf.get(idx, 0) + 1 / (rrf_k + rank)

    # Sort by RRF score, return top-K
    sorted_ids = sorted(rrf, key=rrf.get, reverse=True)[:k_final]
    return [{"id": i, "rrf_score": rrf[i], **all_chunks[i]} for i in sorted_ids]


def precision_at_k(retriever_fn, golden, k=3):
    """Source-level precision: does the expected source appear in top-K?
    This is a coarse metric — it doesn't measure chunk-level relevance."""
    hits = 0
    for entry in golden:
        results = retriever_fn(entry["question"], k_final=k)
        sources = [r["source"] for r in results]
        if entry.get("expected_source", "") in sources: hits += 1
    return hits, len(golden)


def dense_only(query, k_final=3):
    """Dense-only baseline."""
    results = qdrant.query_points(COLLECTION_NAME, query=embed_texts([query])[0], limit=k_final)
    return [{"source": h.payload["source"]} for h in results.points]


def compare_dense_vs_hybrid(k=3):
    #Precision@k on the 5 MP2 questions: dense only vs hybrid.


    golden = []
    for path in (DATA_DIR / "predefined_questions.jsonl", DATA_DIR / "learner_questions.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip(): golden.append(json.loads(line))

    dense_hits, total = precision_at_k(dense_only, golden, k)
    hybrid_hits, _ = precision_at_k(hybrid_retrieve, golden, k)

    print(f"Precision@{k} ({total} MP2 questions):")
    print(f"  Dense only:  {dense_hits}/{total} ({dense_hits/total:.0%})")
    print(f"  Hybrid:      {hybrid_hits}/{total} ({hybrid_hits/total:.0%})")
    print(f"  Delta:       {hybrid_hits - dense_hits:+d}")


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    elif cmd == "compare": compare_dense_vs_hybrid()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant.close()
