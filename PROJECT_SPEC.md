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

## 分站切窗去重与批次结算

训练与评测原文都归属站点，完整原文和被扣除的训练词元不离站，只有窗口回报跨站传输。窗口带原文档偏移，`guarantees_coverage` 校验窗长不小于最短共有片段长度且相邻窗重叠至少 `min_length - 1`，从而任何达到该长度的共有片段都完整落在某一窗内，跨切口不会漏检。`Reconciler` 以 `(文档, 原位)` 为键核对窗口：重复回报只计一次，同位内容或文档总长冲突抛出 `ReportConflict`，缺窗时拒绝交付（`IncompleteBatch`）。评测侧窗口各自成为独立索引文档，匹配不会桥接两个窗口或两份原文。训练窗口用流式最长后缀匹配逐窗扫描，命中还原为原位后仅在严格重叠时合并，覆盖按原文位置统计；评测集保持原样。站点在本地按覆盖区间扣除词元，删除空档两侧的保留片段各自独立，下一词元样本只取片段内上下文并保留 `(文档, 目标原位)` 身份。各站对同一固定模型（`ReferenceModel`）生成回报：重复回报只计一次，冲突回报拒绝结算，回报未齐批次待收；空批可以结束且损失留空，非空批按实际消费样本及其权重结算加权损失。切窗方式或站点划分变化时，覆盖、实际训练样本与结算结果必须与 `full_document_coverage` 表达的完整原文参考批次一致。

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
| `suffixdelta/windowing.py` | Partition documents into overlapping token windows with original offsets. |
| `suffixdelta/dispatch.py` | Position-keyed value objects and conflict types shared by station dispatch. |
| `suffixdelta/stations.py` | Keep full originals on station; reconcile window reports by original position. |
| `suffixdelta/crossmatch.py` | Streaming longest-match coverage of windows against the evaluation index. |
| `suffixdelta/retained.py` | Deduct covered tokens and build in-place next-token samples from retained fragments. |
| `suffixdelta/settlement.py` | Fixed-model weighted batch loss with once-only, conflict-free station reports. |
| `suffixdelta/pipeline.py` | Windowed decontamination orchestration and the full-document reference batch. |
