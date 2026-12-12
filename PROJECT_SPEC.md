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

## 训练遮盖计划

索引词元与训练词元是同一原文的两套分词，各自带版本与原文范围。只有覆盖一段完整训练词元、且原文两端都与训练词元边界对齐的索引命中可选。同篇所选命中不得重叠（半开区间相接允许），各短语组须满足整批配额，否则抛 `MaskingInfeasible` 并列出原因。

合法计划的相对质量为所选命中正有理权重的乘积。计划按文档键、原文起止、短语键排序；`PlanSet.choose(quantile)` 取 `[0, 1)` 有理分位，恰落累计质量分界时归后一段。每次可行性只在跨站合并后的命中集合上枚举，因此换分片或上报顺序得到的计划、选择与边际概率逐位置精确相同。

`marginals()` 给出每个可遮盖训练位置的精确遮盖概率，贡献权重为概率的倒数，故该位置期望贡献为一。`delivery(plan, documents=...)` 按原位置交付已选掩码。`reconcile.audit(plan, receipt, mask_set)` 将加载端实收槽记录与计划比对，分别报告 `missing`、`version`、`bounds`、`weight`、`duplicate`、`unexpected`；同下标旧版本槽即使槽数正确也会以 `version` 缺陷拒绝该次接收，而计划仍可供正确版本使用。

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
| `suffixdelta/masking.py` | Plan training-slot masks from boundary-aligned hits with exact rational marginals. |
| `suffixdelta/reconcile.py` | Reconcile loader receipts against a delivered plan, reporting each defect class. |
| `suffixdelta/fm_corpus.py` | A sampled FM index with exact token-class queries and document restrictions. |
