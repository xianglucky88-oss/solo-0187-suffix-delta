# Suffix Delta

Suffix Delta indexes token sequences from a document corpus. It returns exact overlapping hits and supports comparisons of training data cohorts and immutable corpus snapshots.

## Run locally

Use Python **3.11.2**. The library uses the standard library and runs offline. Run commands from the repository root.

```sh
python3 --version
python3 -m compileall -q suffixdelta
python3 -m suffixdelta.demo positions
```

## Python example

```python
from suffixdelta import Document, build, count, positions

index = build((Document('run-a', ('x', 'x', 'x')), Document('run-b', ('x', 'y'))))
assert count(index, ('x', 'x')) == 2
print(positions(index, ('x', 'x')))
```

## Mask plans for retokenized training data

```python
from fractions import Fraction
from suffixdelta import Document, build, positions
from suffixdelta.selection import Hit, PhraseGroup, plan
from suffixdelta.training import TrainingCorpus, TrainingDocument
from suffixdelta.receipts import expected, reconcile

index = build((Document('run-a', ('a', 'b', 'a')),))
training = TrainingCorpus.build((TrainingDocument('run-a', 2, ('ab', 'a'), ((0, 2), (2, 3))),))
hits = [Hit(hit, Fraction(1, 2)) for hit in positions(index, ('a', 'b'))]
mask = plan([(PhraseGroup('ab', 1), hits)], training, seed=7)
assert reconcile(mask, expected(mask)).satisfied
```

## Workflows

| Command | Check |
| --- | --- |
| `python3 -m suffixdelta.demo positions` | 重叠命中及半开位置与逐词元扫描相符 |
| `python3 -m suffixdelta.demo match` | 最长连续片段、非连续匹配、非重叠选择分别可复算 |
| `python3 -m suffixdelta.demo discriminator` | 最短独有片段的原位可验证 |
| `python3 -m suffixdelta.demo cohorts` | 文档侧计数和覆盖区间与预期一致 |
| `python3 -m suffixdelta.demo structure` | 长度分布与词表及二元片段的计数相符 |
| `python3 -m suffixdelta.demo versions` | 新增及消失的位置随版本调整 |
| `python3 -m suffixdelta.demo fm` | 词元类别及单词元通配符的重叠位置精确，按文档限制后的计数一致 |
| `python3 -m suffixdelta.demo masks` | 遮盖计划仅含训练边界对齐的命中，配额与权重符合整批约束，旧版本回执被拒后正确版本仍生效 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.
