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
| `python3 -m suffixdelta.demo decontam` | 切窗与分站变化时，覆盖、保留样本及批次损失与完整原文参考一致；缺窗与冲突回报被拒绝 |

## 分站切窗去重

评测与训练原文按站点保留，只发送带原文档偏移的重叠窗口。窗口回报按 `(文档, 原位)` 核对：重复只计一份，内容或总长冲突拒绝，缺窗等待补齐。训练窗口经流式最长匹配得到达到最短长度的共有片段覆盖，按原位合并后在站内扣除；保留片段各自独立生成带原位身份的下一词元样本，由同一固定模型按实际消费样本和权重结算批次损失。

```python
from suffixdelta import Document, Station, ReferenceModel, Batch
from suffixdelta.pipeline import windowed_coverage, retained_samples
from suffixdelta.settlement import station_report

eval_station = Station('eval', [Document('e', tuple('zzabcdefghqq'))])
train_station = Station('train', [Document('t', tuple('kkabcdefghkk'))])
coverages, *_ = windowed_coverage([eval_station], [train_station], 5, 3, min_length=4)
samples = retained_samples([train_station], coverages)
model = ReferenceModel('fixed-model')
```

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for input contracts and limits.
