# MiniProject2

Setup
Requires Python 3.10+ and an OpenAI API key.

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your OPENAI_API_KEY in .env
mp2_rag.py loads .env automatically. Qdrant data is written to ./qdrant_storage; set QDRANT_PATH in .env to store it elsewhere.

Usage
python mp2_rag.py ingest     # load, chunk, embed and store the corpus (run once)
python mp2_rag.py validate   # run the 5 questions and check the cited sources
python mp2_rag.py ask        # interactive Q&A; empty line to quit
Example ask session:

? What fee did Colonel Lysander Stark offer Victor Hatherley?

<answer from gpt-4o-mini, citing the story and section>

  Sources:
    - The Adventure of the Engineer's Thumb — The Mysterious Engagement
    - ...
  Latency: ...ms
The embedded Qdrant store can only be opened by one process at a time, so run one command at a time.

How it works
mp2_rag.py implements the 7 functions from the course starter. The validation harness and command-line code at the bottom of the file are the course's own code, left unchanged.

load_corpus reads each corpus/*.txt file. The first line is the story title.
chunk_document is section-aware chunking. The stories use short header lines ("The Death of Julia Stoner"), so each story is first split into sections. Each section is then chunked with chunk_recursive from the W8 Session 2 notebook, which splits at paragraph, then line, then sentence, then word boundaries. Chunks aim for 500 characters and never exceed 800. A chunk never crosses a section boundary, which is what lets every citation name a section. The result is 73 chunks.
embed_texts embeds a list of texts in one API call.
setup_collection drops and recreates the Qdrant collection (1536 dimensions, cosine).
ingest_chunks embeds every chunk and upserts it, with the whole chunk (source, title, section, chunk_index, text) stored as the payload.
retrieve embeds the question and returns the top-k chunks from Qdrant (query_points) with their scores.
answer labels each retrieved chunk [Source: <title> — <section>], wraps the chunks in <retrieved_context> tags, and asks gpt-4o-mini to answer using only those excerpts and to cite them. It returns the answer, the citations, and the latency.
