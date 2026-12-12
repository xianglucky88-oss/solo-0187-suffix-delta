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

```python
from fractions import Fraction
from suffixdelta import Window, evaluate, merge_windows

windows = [Window.complete('run-a', ('x', 'y', 'x')),
           Window.complete('run-b', ('x', 'z', 'y')),
           Window('run-c', 0, 3, ('x', 'y'))]
report = merge_windows(windows).evaluate(('x', 'y', 'z'), '<unk>', 1, Fraction(1, 2))
assert report.reference == ('run-a', 'run-b') and report.pending == ('run-c',)
print(report.perplexity, [(p.document, p.position, p.probability, p.lower, p.upper)
                          for p in report.probabilities])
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
| `python3 -m suffixdelta.demo probability` | 冗余窗口按原文位置合并，留一概率与补全区间在乱序、换站和重复重送后一致 |

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.
