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

## 分来源覆盖差分与对照批

A candidate fragment of a fixed length covers a document when it occurs anywhere in that document as one complete token run. Every document counts at most once per candidate, and windowing or overlap never changes the original positions or the per-document coverage. Only strata that contain documents on both sides take part, where a stratum is the pair of provenance cohort and original token length. The signed difference is the weighted mean of per-stratum coverage rates with each stratum weighted by its two document totals, taken as first minus second.

`compare_fragments(index, first, second, length)` reports every candidate of that length, the full set of fragments tying at the largest absolute difference, and the exact probability that the largest absolute difference over all candidates would reach the observed value when the two group sizes are fixed inside every stratum and all regroupings are equally likely. The enumeration uses exact rational arithmetic and refuses work beyond `max_assignments`. `prepare` attaches the caller's significance threshold; `admit` builds a slot plan only when the threshold admits the batch.

Slot plans bind `(stratum, name)` identities shared by both sides. Each stratum and side has one sampling pool: every hit document is an equally weighted member and every legal next-token position inside such a document is equally weighted within it. Quantiles are exact rationals in `[0, 1)`; ordering follows document key, then original position, and a quantile on a boundary selects the later segment. Distinct slots may name the same position and are tracked by identity. A positive slot count on a side with no legal position reports the stratum and side and withholds the whole batch; strata with zero slots need no sampling. Serialized plans replay identically after relocation, so verdicts, paired positions, contexts, targets and complete-pair loss differences are unchanged.

`collect(plan, first_entries, second_entries)` waits while either side has not reported, excludes misaligned or unknown reports from pairing, separates identical resends from conflicts, and averages `first - second` over complete pairs only; with none it returns an empty result.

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
| `suffixdelta/control.py` | Gate a control batch on the caller's significance threshold and build its slot plan. |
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
| `suffixdelta/slots.py` | Freeze paired next-token slots and reconcile independently reported losses. |
| `suffixdelta/strata.py` | Compare full-document fragment coverage by stratum with an exact regrouping probability. |
| `suffixdelta/subsequence.py` | Separate contiguous search from ordered, noncontiguous corroboration. |
| `suffixdelta/transition_report.py` | Summarize corpus construction overhead and literal-token transitions. |
| `suffixdelta/unique.py` | Track zero, exclusive-document or mixed ownership of each suffix class. |
| `suffixdelta/verify.py` | Reference exact scans and structural invariants for small corpora. |
| `suffixdelta/vocabulary.py` | Expose actual token support without leaking internal boundary sentinels. |
| `suffixdelta/suffix_order.py` | Build suffix order by doubling equivalence classes on a sentinel-terminated text. |
| `suffixdelta/wavelet.py` | Packed wavelet matrix for rank and access over the Burrows–Wheeler column. |
| `suffixdelta/fm_intervals.py` | Resolve token classes through unions of half-open suffix-row intervals. |
| `suffixdelta/fm_corpus.py` | A sampled FM index with exact token-class queries and document restrictions. |
