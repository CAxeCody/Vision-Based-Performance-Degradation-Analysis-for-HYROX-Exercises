# Lunge 深度 MLP 与时间指标

同日更新：已根据用户补充的 15 视频标注训练 yellow/green 二分类 pilot。
见 `results/latest_lunge_binary/README.md`。网络输出为 2 类，red 未训练；
下文三分类设计仍保留用于后续数据充足时训练。训练 23 green + 1 yellow，
validation/test 均只有 green，不能报告独立 yellow/red 泛化。
用户确认 red 标准为“真实最低点明确可见后膝未触地”，不是下蹲途中的状态。

这是一条可选 assessment 路径，参考队友的“小型语义 MLP + 人工标签 + 缺失时拒绝判断”。
默认共享 pipeline、lunge 分段、原始缓存和公共 v1.0 schema 不变。
检测次数仍是 baseline 的候选完整周期；分类器不会补回漏检动作。

## 实现范围

- `prepare_lunge_depth_data.py`：用人工最低点提取特征，包含被检测器漏掉的动作，避免只在检出的动作上准备训练数据。
- `sandbag_lunge_depth.py`：原始可见、画面内关节的投影深度代理与特征。
- `semantic_mlp.py`：NumPy 实现 6→8→4→3 / ReLU / dropout 0.1 的 107 参数网络。
- `train_lunge_depth_mlp.py`：人工标签校验、分组防泄漏、归一化、训练、保存、分 split 指标。
- `run_lunge_assessment.py`：可选加载 lunge checkpoint，生成深度和时间指标；默认所有判定 Unverified。
- `sandbag_lunge_overlay.py`：观测骨架、候选 rep 与深度文字；输出静音 MP4。

采用相同的小网络思路，但不是队友 Torch 训练脚本的逐字移植。初始化、全批次更新等细节不同，
Wall Ball 权重和 lunges JSON 权重不兼容。无需新增学习框架依赖；仅使用项目现有 NumPy。

## Lunge 的输入不是 Wall Ball 下蹲深度

对左右侧分别计算：

```text
gap = (ankle_y_px - knee_y_px) / torso_length_px
torso_length_px = distance(shoulder_px, hip_px)
```

在最低点前后各 0.20 秒，要求每侧 shoulder/hip/knee/ankle 可见且在画面内，
各侧至少 80% 有限值并有连续 3 帧可用。不用项目插值或预测坐标填入训练特征。
选窗口 median gap 较小的一侧，作为较低膝的 rear-knee 投影代理。提取：

| 特征 | 含义 |
|---|---|
| gap_p10 / gap_median / gap_p90 | 窗口内 gap 的分位数 |
| stable_min3 | 连续有效三帧 median 的最小值 |
| gap_mean / gap_std | 窗口均值与标准差 |

投影 gap 受透视、脚的位置和姿态错误影响，选侧也不是已验证的前后腿身份。
它不是膝盖到实际地面的距离，更不能证明 knee-ground contact。
所有特征用训练集 mean/std 标准化；测试数据不参与拟合。

## 标注模板与人工工作

先运行：

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/prepare_lunge_depth_data.py --annotations annotations/sandbag_lunge_bottoms.csv --output outputs/lunge_depth_labels_new
```

输出 `label_template.csv`。旧最低点标注保持不变。现有 21 行中：18 次完整，
12 次完整动作有可用深度特征；其余行保留原因。没有自动产生质量标签。

需要人工填写：

| 列 | 填什么 |
|---|---|
| label | red / yellow / green；看不清时 Unverified |
| reviewer | 标注人 |
| label_reason | 具体可见的判断依据 |
| view_reviewed | yes；仅在确认目标人物和视角适合判断后填写 |
| source_group | 关联的同一原片、裁剪和多视角必须使用相同 group |
| subject_id | 同一个运动员使用相同 ID；未知则留空，不能宣称跨人泛化 |
| split | train / validation / test；先按原片和人物分组再指定 |

green = 依据组内明确 rubric 判断深度足够；yellow = 可接受但临界；red = 深度不足。
应先约定判断标准并交叉复核少量样本，再扩大标注规模。不要从膝角阈值生成伪标签，
也不要用 MediaPipe visibility 作为动作质量标签。Unverified 不是 yellow 或 red。
人工质量标签不能解决坐标真值问题；这不是姿态恢复模型。

训练会排除不完整周期、不可用特征、空标签和 Unverified；已决定的标签必须附有 reviewer、
reason 和 view review。训练集必须有三类，且至少两个 source groups；还必须有独立 validation/test。
已知 subject 和视频哈希都不能跨 split。不同机位/不同编辑必须人工关联，哈希本身不能识别它们。
未知 subject 会明确阻止跨人泛化声明，而不会伪造身份。

## 训练和推理

标注完成后：

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/train_lunge_depth_mlp.py --dataset path/to/reviewed_labels.csv --output outputs/models/lunge_depth_v1
```

固定 seed 5810、400 epochs、class-balanced CE、AdamW lr 0.005、weight decay 0.001。
保存最后一个 epoch，不依据 test 选择权重或种子。可另行预先指定 seeds 5811/5812，
分别运行到不同目录，完整报告而不是选择 test 最好的一个。
输出 checkpoint JSON、逐 epoch loss、逐样本预测、split confusion/指标、标签快照和输入/code hashes。
缺少某类的 holdout 不报告完整三类 macro-F1 或 balanced accuracy。

```powershell
.\.venv-hyrox\Scripts\python.exe -B src/run_lunge_assessment.py --video data/sandbag_lunges/sl1.mp4 --depth-checkpoint outputs/models/lunge_depth_v1/lunge_depth_mlp.json --view-reviewed --overlay-video
```

未训练前直接去掉 `--depth-checkpoint`，即可验证完整导出和视频；不会使用随机权重生成真假评分。
`--view-reviewed` 只在人工确实复核人物/视角后使用。没有该复核，模型也拒绝给深度颜色。
checkpoint 必须满足 exercise、features、label semantics 和 feature version 的严格一致性。
采用 argmax，不继承 Wall Ball 的 0.03 红黄边界校准。softmax scores 未做概率校准。

## 新增输出

公共 7 个 baseline 文件照常输出，另有：

- `lunge_depth_assessment.csv`：每个接受周期的特征、颜色、分数、证据、模型 hash。
- `lunge_depth_proxies.csv`：双侧逐帧原始 gap 和 visibility；空白保留缺失。
- `lunge_temporal_features.csv`：下蹲/起身时间、比值、双侧 ROM/躯干倾斜、相邻已检出最低点间隔。
- `lunge_temporal_summary.json`：按相同 leading-leg 代理分组，至少 6 个可靠周期才比较前 3 与后 3 的 median。
- `lunge_assessment_manifest.json`：模型是否启用、特征版本、缓存/code hash、视角复核状态。
- 可选 `annotated.mp4` 和 `render_manifest.json`：静音诊断视频，不保留原音轨。

相邻“检出”最低点之间可能漏了动作，不能直接当作实际步频。
这些时间指标是描述性变化；尚无经过人工质量监督验证的整体 AQA、协调性评分或生理疲劳标签。
保留 same-side 分组以避免简单地把前后腿差异解释成退化；前腿代理本身仍有误差。

## 验证与当前状态

初次准备阶段尚无真实 lunge MLP 权重，旧 5 视频 readiness snapshot 全为 Unverified。
后续 yellow/green pilot 权重与限制见本文顶部更新，不应把旧快照当作新模型预测。
当前已运行的待标注模板是 `annotations/lunge_depth_label_template_v1.csv`，
特征来源记录在同名 `.source.json` 中；填标签时建议另存为 reviewed_labels.csv。
实际视频/缓存导出已运行，并逐表核对与旧 baseline 完全一致（除 run_id），events 也一致。
候选数仍为 2/5/1/0/2，不能把新增 assessment 当作召回率提升。

测试覆盖有限差分梯度、train-only 归一化、分组/人物/原视频防泄漏、语义 checkpoint 拒绝、
训练与重载、缺失观测拒绝、未复核视角拒绝、同前腿时间比较、缓存保护和 MP4 帧数检查。
合成数据仅用于测试代码，不会作为真实训练集或实际准确率报告。
本次完整本地测试为 74 passed、2 skipped；队友新分支的完整测试未合并到此分支运行。

本次代码与文档使用 OpenAI Codex 辅助编写，真实标签需人工判断。
