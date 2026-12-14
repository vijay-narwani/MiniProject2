# MP2 Reflection

## What worked

The ingestion pipeline processed all 5 Sherlock Holmes stories into 72 chunks
(12 / 13 / 13 / 16 / 18) and stored them in the Qdrant collection in a single
embedding call. Splitting each story at its section headers before chunking
meant every chunk carried a story *and* a section, so each answer could cite
something like *The Adventure of the Speckled Band — The Death of Julia
Stoner*, which made answers quick to check against the text.

The "use ONLY the excerpts" system prompt also held. When I asked `who killed
Julia and how?`, retrieval returned only The Death of Julia Stoner and Helen's
Predicament, which don't reveal the killer. Instead of falling back on what
gpt-4o-mini knows about the original story, it answered that the excerpts
"do not provide a definitive answer".

Dense and hybrid retrieval both reached 100% source-match (Precision@3)
across the 10 evaluation questions. When the whole answer sat in one chunk,
the facts were complete too: q7 (Colonel Stark's fee and conditions) matched
4/4 and q8 (the League's dissolution date) 3/3.

## What didn't work

Although retrieval always found the correct story, answer accuracy was
inconsistent. The Blue Carbuncle goose-trail question (q10) scored 0/5 facts
and the Irene Adler marriage question (q6) scored 0/3. Retrieving the right
document doesn't guarantee retrieving the exact evidence needed.

The pattern is that the answer often sits in a later section that shares few
words with the question. For q2 and the Julia question, the swamp adder and
bell-rope are explained in The Vigil and The Explanation, but "Julia" and
"Stoke Moran" pull in the earlier sections. q10's answer is spread across
three sections, more than k = 3 can cover.

A vague question exposed a second problem. `who took the train from where and
why?` retrieved chunks from three different stories, and the answer stitched
Hatherley and Helen Stoner together. It said Hatherley's reason "is not
mentioned", although it is, in a section that wasn't retrieved.


## What I'd change

With another 5 hours, I'd improve retrieval and answer accuracy rather than
change the embedding model. Specifically:

1. **Measure retrieval by section, not just by story.** Add an
   `expected_section` to each question and check whether that section is in
   the top-k. Source-match is already 10/10, so it can't show whether a
   change helps.
2. **Retrieve more for multi-section questions.** Raise k to 5–6 and compare
   facts matched for q2, q9 and q10 before and after.
3. **Tighten the prompt** so a multi-part question gets every part answered,
   or a clear "not in the excerpts" for the missing part, instead of mixing
   characters from different stories.

## One surprise

The biggest surprise was that dense-only and hybrid retrieval scored exactly
the same Precision@3 (100%), with no measurable improvement from hybrid, while
fact-matching scores stayed much lower. Finding the correct source document is
not the same as retrieving the precise information needed to answer.

A related surprise: my "easy" question did worse than my hardest one. q6, a
single named fact (whom Irene Adler married), matched 0/3, while q9, the
three-section photograph trick, matched 4/6. What is easy for a person to
answer isn't necessarily easy to retrieve.

## Stretch: did hybrid help on this corpus?

I added the W9 hybrid retriever (BM25 + dense, fused with RRF, k = 60) from the
W9 Session 1 notebook. It made no measurable difference: Precision@3 was 10/10
for both.

My explanation is that each story has its own distinctive names (Jabez
Wilson, Hatherley, Irene Adler, Roylott), so picking the right *story* is
already easy for dense embeddings. The exact-term matching that BM25 adds
mattered more on W9's policy documents, which share a lot of vocabulary. The
real weakness here is choosing the right *section* within a story, and
source-level Precision@3 can't measure that.
