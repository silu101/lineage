# Sprint log

Apart AI x Epistemics sprint, 13–15 November 2026. Everything dated before
13 November is pre-existing work. Newest entries first.

## Pre-existing work (before 13 November 2026)

### 2026-11-12 — OCR for pictures and videos (pre-existing)

Moved forward from "later" at the user's request; step 5 (independent evaluation) paused.

Added
- `lineage/media/` (extra `ocr`: Pillow, pytesseract; Tesseract and ffmpeg programs):
  OCR engines (local Tesseract with per-word confidence; Claude vision, logged and capped),
  disk cache by image content; video frames at scene changes and every N s via ffmpeg,
  repeated captions merged with times; posts and carousels turned into documents with
  "Source:" lines as citations (DOI / arXiv / URL, bare domains, or a named reference
  matched only on a confident Crossref hit); `--source URL` for creator-supplied links.
- Guard: numbers OCR read with low confidence are listed on the source; a traced claim
  containing one gets a note, and number-drift flags based on it carry a warning.
- `WebCorpus.add_document`; `Source.uncertain_text`; text scope "ocr".
- CLI: `lineage ocr PATH`; `trace` and `doc` accept an image, a slide folder or a video;
  `--ocr tesseract|claude`, `--source`, `--every`.
- 12 new tests (`tests/test_media.py`): fake OCR engine for the logic, real ffmpeg for frame
  extraction; the real-Tesseract test is skipped until Tesseract is installed. 78 in total.

Limits
- Spoken words in videos are not read (no speech transcription).
- Not yet tried on a real post: Tesseract is not installed on this machine yet, and no
  Claude vision call has been made.
- Caption times are shown by `lineage ocr` but not carried into claims.

### 2026-11-11 — Step 3: optional LLM claim splitting (pre-existing)

Added
- `lineage/extract.py`: `Extractor` interface; `RuleExtractor` (one claim per sentence) and
  `LLMExtractor`, which sends only likely compound sentences, asks for structured JSON
  splits, and keeps a split only if every part is grounded in its sentence (numbers, words,
  hedges attached to numbers); otherwise the sentence stays whole. Disk cache of splits;
  every call logged and capped; refusal / cut-off / bad JSON fall back to sentences.
- `Claim.extracted_by` and `Claim.from_sentence`; trees note the original sentence.
- Tracer: `trace_claim` traces an already-extracted claim; `trace(..., extractor=)` splits
  only the sentence that matches the query.
- CLI: `--extract rules|llm` on `trace` and `doc`.
- 9 new tests (`tests/test_extract.py`, fake clients); 66 in total.

Not yet done
- No live model calls have been made, so split quality on real articles is untested.
  Model and effort defaults (`claude-sonnet-5-5`, `low`) are unmeasured choices.

### 2026-11-11 — Step 4: cost and call logging (pre-existing)

Done before step 3 so that the first paid model calls (LLM claim extraction) are logged
and capped from the start.

Added
- `lineage/calllog.py` (stdlib): one JSON line per model call with component, model,
  tokens (incl. cache reads/writes), estimated cost, seconds, status (ok / refusal /
  truncated / error), escalation flag and the claim being traced; per-run and monthly
  spending caps checked before every call against the worst case; summaries.
- `lineage/data/prices.json`: list prices from Anthropic's model table as cached on
  2026-11-03, with a pointer to the pricing page. Jev's price is unknown (null).
- CLI: `--budget`, `--monthly-budget`, `--log` on trace / doc / eval; `lineage costs`
  (`--month`, `--run`); an end-of-run line with calls, cost, network requests, cache hits.
- 13 new tests (`tests/test_calllog.py`, fake clients only); 57 in total.

Changed
- `LLMJudge`: logs every call; reads the text block rather than `content[0]` (current models
  return a thinking block first, which would have crashed the old code); `max_tokens`
  400 → 2048 so thinking does not cut the verdict off; refusal, cut-off and unparseable
  replies raise `LLMError` after being logged; the client can be injected for tests.
- `ClassifierJudge`: logs each classify call. `CascadeJudge`: tags escalated calls and keeps
  the cheap verdict if the LLM call fails.
- No live model calls were made: everything was tested with fake clients.
- Decision (2026-11-11): the LLM judge stays on `claude-sonnet-5-5` by default
  ($2/$10 per MTok); `LINEAGE_LLM_MODEL` overrides it.

### 2026-11-11 — Step 2: citation extraction (pre-existing)

Added
- Footnotes and reference lists in HTML (`fetch/web.py`): fragment links such as
  Wikipedia's `#cite_note-…` and arXiv's `#bib.bib12` are resolved to their reference entry,
  which is cited by DOI, then arXiv id, then original URL (archived copies last). Footnote
  labels like "[3]" are removed from the claim text; links to sections, figures and tables
  keep their words and are not citations. Reference lists are no longer read as claims.
- Link filtering: share buttons, a wiki's links to its own articles, Wikipedia maintenance
  tags ("[citation needed]") and arXiv's inline footnotes are dropped.
- HTML tables: each row becomes a sentence naming its columns, with two-row headers merged.
- Plain-text citations (`fetch/citations.py`) for PDF text: reference section found and split
  into entries; numbered and author-year citations matched to single entries.
- References without links are resolved lazily: DOI or arXiv id in the text, else Crossref
  with a title-and-year check (`papers.resolve_reference`).
- Papers: full text now comes from arXiv HTML first (also for journal papers whose arXiv id
  Semantic Scholar knows), then the publisher page, then the PDF.
- HTTP client honours robots.txt Crawl-delay; 3 s gap for the arXiv API.
- 17 new tests (`tests/test_citations.py`); 44 in total.

Changed in the core
- Parser: no sentence break after "et al.", "e.g.", "Fig." and initials such as "J."
  (known cost: a sentence ending in a capital letter, like "vitamin D.", joins the next one).
- Passage ranking: shared numbers weigh double; "avg" matches "average".
- Drift: digits inside names (CO2e, A100) are no longer read as numbers.
- Planted-distortion score unchanged (44/45); the coffee demo output unchanged.

Live checks (results as observed)
- Wikipedia "Environmental impact of AI": 94 footnote citations resolved, 25 to DOIs (the
  stdlib extractor is used because it keeps footnotes; trafilatura drops them).
  Before the fix, the page's `<html>` class name containing "menu" hid the whole page.
- Epoch AI "How much energy does ChatGPT use?" → Chatbot Arena (arXiv HTML): the
  passage finder now lands on the table row "Avg. # Tokens per Response: 269.0" for both
  the 261 and 269 claims. 261 is flagged as a changed number. The heuristic judge still
  says not_mentioned for 269 (the row shares the number but few words): judge weakness.
- Wikipedia → Nature Sci. Rep. 2024 (publisher HTML, full text): the article's
  "130 to 2900 times lower" merges two ranges from the paper (130–1500 for text,
  310–2900 for images). Found the right passage; the verdict wording is imperfect.
- Wikipedia → FAccT 2024 "Power Hungry Processing" (ACM DOI, abstract only) → arXiv
  2311.16863 HTML via Semantic Scholar, full text. Wikipedia attributes "about 9% of a
  smartphone charge for 1,000 prompts" to classification tasks; the passage found gives 9%
  for the most efficient text *generation* model. Possible attribution drift; needs a
  human check before it is reported as an error.

### 2026-11-11 — Step 1: fetchers and cache (pre-existing)

Added
- `lineage/fetch/`: HTTP client (robots.txt, per-host delay, retry on 429/503, size cap),
  local cache, web page extractor (stdlib; trafilatura if installed), paper lookup via
  OpenAlex, Semantic Scholar and arXiv, PDF text via pypdf if installed, and `WebCorpus`,
  which fills the same structure as the local `Corpus` on demand.
- CLI: `lineage fetch URL`; `trace` and `doc` accept a URL; `--refresh`, `--cache-dir`,
  `--abstract-only`.
- `Source.text_scope` (full / abstract / none) and `Source.retracted`, shown in the output.
- Optional extras `web` and `pdf` in pyproject.toml.
- 18 new offline tests (`tests/test_fetch.py`, fictional fixtures); 27 tests in total.

Changed in the core
- Tracer: only a source already on the current branch counts as a circular citation;
  two branches citing the same source used to be reported as circular.
- Tracer: notes when a source was read as an abstract only, when a source is retracted,
  and when the traced sentence is only a loose match for the words given.
- Parser: sentences are never joined across a blank line (headings, list items).
- Drift: "between X and Y" is now read as a range, like "X–Y".

Live checks (not tests; results as observed)
- arXiv 1706.03762: full text from PDF. DOI 10.1038/s41586-020-2649-2: OpenAlex metadata
  and open PDF. Epoch AI, MIT Technology Review, Wikipedia pages: text and links extracted.
- iea.org returned 403 to the tool's honest User-Agent; reported as inaccessible.
- Epoch AI, "How much energy does ChatGPT use?": cites Chiang et al. (arXiv 2403.04132)
  as both 261 and 269 tokens per response; the paper's table says 269.0. Lineage flagged
  261 as not in the source, but chose the wrong passage (numbers in PDF tables are hard
  for the passage finder) and so also failed to support the correct 269.
- Same article: "about 25% of TDP" for BLOOM is the article's own calculation from the
  paper's 1664 W over 16 GPUs at 400 W TDP (≈26%); the judge has no verdict for derived
  numbers and returned not_mentioned.

### Before 2026-11-11 — v0.1 offline core (pre-existing)

Parser, passage ranking, drift checks, recursive tracer, heuristic / classifier / LLM /
cascade judges, JSON export, planted-distortion evaluation, 9 tests. See README.

## Sprint work (13–15 November 2026)

### 2026-11-15 — Telephone-game evaluation

Question: does checking a claim only against the source it cites miss drift from
earlier in the chain, and does tracing to the original catch it?

- `lineage/data/telephone.json`: 30 chains (10 upstream drift, 10 last-step drift,
  10 faithful). Source sentences are verbatim from 25 real papers' abstracts
  (OpenAlex, fetched today; the builder `examples/telephone/build_chains.py` checks
  each one). The three retellings per chain are synthetic, written for this test.
- `lineage/telephone.py` + `lineage telephone`: runs any judge under three
  conditions (one step, every step, origin) and reports flag rates with Wilson
  intervals and every wrong call.
- Free rule-based baseline: upstream drift caught 1/10 one step, 8/10 at the origin,
  8/10 every step (3x the checks). Last-step drift 6/10 in all conditions. Faithful
  chains wrongly flagged: 0/10 one step, 1/10 every step and origin.
- Bugs found and fixed by this set: a number followed by a comma ("HR = 1.48,") was
  skipped as a sample size; "higher… lower" on both sides was read as a
  contradiction (now compares word counts). First-run results kept in
  `results/telephone_heuristic_v0.txt` (faithful false alarms 3/10 at the origin).
  The older distortion set still scores 44/45.
- Weaknesses: the rule judge misses all 5 scope widenings, the hedge "can", and a
  figure attached to the wrong group; one faithful chain still false-alarms because
  the source sentence contains an unrelated negation. Labels are by construction;
  the same person wrote the rules and the chains.
- Tests: 7 new (88 in total).
- Model judges (run through OpenRouter; new `lineage/openrouter.py` adapts it to the
  judge's client interface with only the standard library; `--judge
  openrouter:<model>` and `--judge llm:<model>`; 2 new tests, 90 in total):
  - Upstream drift: Haiku 5.5 0/10 one step, 9/10 every step and origin; Sonnet 5.5
    0/10, 8/10, 8/10.
  - Last-step drift: Haiku 9/10, 9/10, 8/10; Sonnet 9/10, 9/10, 7/10. Misses at the
    origin are scope widenings after three rewordings.
  - Faithful chains: no false alarms from either model in any condition.
  - Both models passed a dropped "suggests" (the rules caught it) and a dropped "can"
    (all three missed it);
    Sonnet passed the EU range-end claim at the origin.
  - Cost: 240 calls, $0.19 estimated (Haiku $0.012, Sonnet $0.17), cap was $2.
  - One run per model; flagged means verdict other than "supports".
- Packaging: `pyproject.toml` now lists only the `lineage` package (the new
  `results/` folder broke installs).

### 2026-11-14 — OCR testing material and fixes

- `examples/media/make_demo.py`: builds a fictional 3-slide carousel and a 9-second video
  of the same slides. They cite a real paper (Tomlinson et al. 2024, Scientific Reports,
  doi:10.1038/s41598-024-54271-x) and quote only the top of its ranges (1500x, 2900x),
  a planted number drift.
- Post builder: handles (@…), hashtags and fragments under three words without a number
  are no longer read as claims (1 new test; 79 in total, 1 skipped).
- Tesseract 5.5.4 installed (Homebrew); the real-OCR test now runs.
- Live run on the demo (Tesseract, real network):
  - Carousel: mean word confidence 93%; DOI on the last slide read correctly and
    applied to every slide. Found and fixed: "AI" read as "Al" (fixed when a lower-case
    word follows, so "Al Gore" stays), and one sentence split across two OCR blocks
    (re-joined when a block does not end a sentence and the next starts lower case).
  - Drift rule change: a single number that is one end of a two-sided range in the
    source ("between 130 and 1500") is now flagged as number_changed; before, it was
    flagged only when the source also gave a central estimate. The planted 1500x and
    2900x claims went from HOLDS UP to DRIFTED against the real paper (Nature page,
    full text). Planted-distortion dev score unchanged (44/45); coffee demo unchanged.
  - Video (9 s, 3 slides): 3 captions after merging, 94% confidence, same verdicts.
    Caption times are approximate (to within the frame interval).
- Tests: 81 passed, 0 skipped.
- Still untested: real posts (photos, stylised fonts, busy backgrounds) and the Claude
  vision engine (no paid calls made).
