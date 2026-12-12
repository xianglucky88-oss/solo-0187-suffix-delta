# Suffix Delta 算法规格

以多文档后缀自动机登记子串终点，查询出现频数、重叠位置、共同片段、语料差分及最短独有判别串。

## Corpus model

A document has a unique key, string tokens and an optional cohort. Empty documents are valid. Distinct separators prevent cross-document occurrences. Queries take nonempty sequences of nonempty string tokens.

## Index construction

A suffix automaton groups substrings by end positions and clones states as needed. Euler intervals in the suffix-link tree make each state’s marked endpoints a queryable range. The completed snapshot is immutable.

## Query results

Hits use zero-based half-open token offsets. Longest matching selects the earliest query start for equal lengths. The shortest unique discriminator orders by length then lexical token order. Overlapping coverage unions the corresponding intervals.

## Snapshots and cost

Version comparison compares positions between two complete indexes. The build limit counts source tokens and separators. Results that enumerate occurrences or output all candidates can cost more than traversal of the pattern itself.

## 采样 FM 索引定位类别模式

`build_fm(documents, sample_rate=16)` builds a second immutable index. `FMIndex.count` and `FMIndex.positions` accept a sequence of literal tokens, finite token classes, and `None` (one ordinary token). Reserved separator and sentinel symbols prevent cross-document hits. Document-specific counts use sorted suffix-row postings and avoid locating each hit. Position queries recover original offsets using sampled suffix coordinates. `max_steps` bounds backward interval-extension operations; postings still use linear space in corpus size.

## 固定评测集的训练去重

Windowed site batches reassemble each original by document key and position before any lookup, so shared runs crossing window splits are found and overlapping window copies never double a position. Shared contiguous runs that reach the declared minimum length are deducted on-site; positions no window covers stay pending and contradictory windows refuse delivery. Next-token samples keep only positions whose full context window survives, so tokens on opposite sides of a removed gap never form one context. Evaluation documents stay unchanged: covered original positions are delivered once per evaluation key with the original token total as the coverage denominator. Windowing, overlap and site assignment do not change the delivered samples, the valid sample count or the exact weighted average loss, which all match a centrally prepared batch; with no valid sample the loss is null. Full originals never leave their site.

## Module map

| Module | Responsibility |
| --- | --- |
| `suffixdelta/absent.py` | Shortest prefix of a query that falls outside the indexed language. |
| `suffixdelta/automaton.py` | Online suffix automaton with clone redistribution and suffix links. |
| `suffixdelta/builder.py` | Construct the corpus index and publish only once every document is indexed. |
| `suffixdelta/cohorts.py` | Resolve document sets and exposure denominators by corpus provenance. |
| `suffixdelta/common.py` | Return the longest contiguous match with stable query-side ties. |
| `suffixdelta/complexity.py` | Count distinct real substrings by equivalent endpoint classes. |
| `suffixdelta/contrast.py` | Use possible start positions as a cohort-size-adjusted denominator. |
| `suffixdelta/coverage.py` | Union matched positions with overlap and touching endpoints handled once. |
| `suffixdelta/delta.py` | Compare a fixed pattern against two independently frozen corpus versions. |
| `suffixdelta/discriminator.py` | Search the shortest source substring absent from every other document. |
| `suffixdelta/document_counts.py` | Group exact occurrences by source without conflating corpus frequency. |
| `suffixdelta/documents.py` | Frozen documents with stable keys and strictly nonempty string tokens. |
| `suffixdelta/euler.py` | Lay out suffix-link subtrees as contiguous entry-index intervals. |
| `suffixdelta/extensions.py` | Measure actual one-token left and right contexts at matched positions. |
| `suffixdelta/index.py` | Immutable indexed corpus shared by all substring workflows. |
| `suffixdelta/ingest.py` | Document separators inhabit a distinct token namespace. |
| `suffixdelta/lookup.py` | Exact state lookup and corpus counts without materializing positions. |
| `suffixdelta/matcher.py` | Consume an arbitrary token stream and retain longest suffix match states. |
| `suffixdelta/ngrams.py` | Enumerate supported fixed-length paths in lexicographic token order. |
| `suffixdelta/nonoverlap.py` | Greedy cardinality-optimal disjoint matches for a single pattern. |
| `suffixdelta/occurrences.py` | Store each physical token endpoint once in suffix-link Euler order. |
| `suffixdelta/pattern.py` | Public patterns are nonempty sequences of corpus tokens. |
| `suffixdelta/positions.py` | Convert physical endpoints to half-open source coordinates. |
| `suffixdelta/repeats.py` | List one longest separator-free representative per repeated endpoint class. |
| `suffixdelta/representatives.py` | Find clean representatives for states without scanning the full end-position sets. |
| `suffixdelta/state.py` | Mutable construction state and immutable published transitions. |
| `suffixdelta/subsequence.py` | Separate contiguous search from ordered, noncontiguous corroboration. |
| `suffixdelta/transition_report.py` | Summarize corpus construction overhead and literal-token transitions. |
| `suffixdelta/unique.py` | Track zero, exclusive-document or mixed ownership of each suffix class. |
| `suffixdelta/verify.py` | Reference exact scans and structural invariants for small corpora. |
| `suffixdelta/vocabulary.py` | Expose actual token support without leaking internal boundary sentinels. |
| `suffixdelta/suffix_order.py` | Build suffix order by doubling equivalence classes on a sentinel-terminated text. |
| `suffixdelta/wavelet.py` | Packed wavelet matrix for rank and access over the Burrows–Wheeler column. |
| `suffixdelta/fm_intervals.py` | Resolve token classes through unions of half-open suffix-row intervals. |
| `suffixdelta/fm_corpus.py` | A sampled FM index with exact token-class queries and document restrictions. |
| `suffixdelta/windows.py` | Positioned training windows declare the original key, offset and total length. |
| `suffixdelta/originals.py` | Reassemble originals from windows; gaps stay pending, contradictions refuse. |
| `suffixdelta/evalset.py` | The fixed evaluation set shared unchanged with every site. |
| `suffixdelta/cleaned.py` | Deduct shared runs reaching the minimum length and derive position samples. |
| `suffixdelta/eval_coverage.py` | Covered evaluation positions reported once per document key. |
| `suffixdelta/sites.py` | Sites reassemble and scrub their own windows; originals stay on-site. |
| `suffixdelta/evaluate.py` | Fold the per-slot loss over canonical samples with positive rational weights. |
| `suffixdelta/delivery.py` | Merge per-site artifacts and the central reference batch into one delivery. |
