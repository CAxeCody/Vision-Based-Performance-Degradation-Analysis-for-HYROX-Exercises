# Sandbag Lunges：当前文件与使用方式

这份文档是 lunges 的统一说明。一次单腿下蹲并恢复站起算一次，左右腿各一次算两次。
目前分为两个任务：规则分段统计动作，小型 MLP 预测已分段动作的深度类别。
MLP 不补回漏检动作，也不判断整体比赛有效性或生理疲劳。

新增 [Lunge AQA](LUNGE_AQA.md)：复用公共比较引擎，按前腿和连续视角比较动作时间、
膝关节活动幅度与躯干变化；输出图表、可核查反馈及视频。证据不足时拒绝比较，
不生成未经验证的整体质量分数。入口为 `src/run_lunge_aqa.py`。

## 当前状态

- 原始数据：15 个视频、66 条人工记录，其中 58 次完整动作。
- 当前模型：6→8→4→2，yellow/green 二分类；训练 23 green + 1 yellow。
- 验证 2 green，测试 3 green；没有独立 yellow/red 评估，不能宣称可靠泛化。
- red 人工标准：真实最低点明确可见后膝未触地；目前没有自动 red 或触地检测器。
- 证据缺失保持 Unverified。yellow 是语义上的临界深度，不表示看不清。

## 文件夹用途

| 文件夹 | 内容 |
|---|---|
| `data/sandbag_lunges/` | 原视频与人工 Excel；编辑标注的原始来源，Git 忽略 |
| `annotations/` | 当前 66 条动作时间标注的机器可读导出与来源说明 |
| `src/` | 准备数据、训练、分析、评估的命令入口 |
| `src/hyrox/exercises/` | lunge 检测、深度特征、assessment、视频叠加 |
| `src/hyrox/` | 公共 MLP、事件匹配，以及共享姿态/几何/信号/导出模块 |
| `tests/` | 自动测试 |
| `docs/` | 本文；lunge 旧说明已合并 |
| `results/latest_lunge/` | 唯一结果入口：model 模型、example 示例、evaluation 评估 |
| `outputs/pose_cache/` | 16 个原始 pose 缓存，含其他动作；复用可避免重跑 MediaPipe |
| `outputs/runs/` | 首次评估引用的 5 个 lunge 运行及原有 Wall Ball 运行 |
| `.venv-hyrox/` | Python 环境，与原始数据一起保留 |

## 数据文件

| 文件 | 用途 |
|---|---|
| `data/sandbag_lunges/sl1.mp4` 至 `sl14.mp4`、`test.mp4` | 15 段原视频 |
| `data/sandbag_lunges/manually_annotate.xlsx` | 人工最低点、完整性、备注与深度标签；未修改 |
| `annotations/sandbag_lunge_bottoms.csv` | 当前 66 行时间标注：video/manual_rep_id/bottom_s/complete/note |
| `annotations/sandbag_lunge_bottoms.source.json` | Excel 来源、哈希、导出字段和行数 |
| `annotations/README.md` | 数据入口与当前/冻结标注的区别 |

当前质量标签保存在 Excel；训练时使用的固定副本在
`results/latest_lunge/model/manual_annotations.csv`，含 label。
`model/labeled_dataset.csv` 还包含提取特征、分组、split 和排除状态。
不要把初次 21 行标注或空模板当成最新训练标签。

## 源码：每个文件做什么

| 文件 | 功能 |
|---|---|
| `src/run_shared_pipeline.py` | 公共视频/缓存入口，`--exercise sandbag_lunge` 运行规则 baseline |
| `src/prepare_lunge_depth_data.py` | 在人工最低点附近提取特征，生成新的待标注模板，不自动制造标签 |
| `src/train_lunge_depth_mlp.py` | 校验标签与分组，训练、保存 checkpoint 和分类指标；支持二/三分类 |
| `src/run_lunge_assessment.py` | 运行 baseline 后附加深度预测、时间指标和可选视频 |
| `src/evaluate_lunge_baseline.py` | 比较人工最低点和已保存检测结果，生成匹配/漏检/误检统计 |
| `src/hyrox/exercises/sandbag_lunge.py` | 双侧膝角检测、周期边界、ROM、前腿代理与可靠性 |
| `src/hyrox/exercises/sandbag_lunge_depth.py` | 原始可见关节的膝-踝高度差/躯干长度及 6 个窗口统计特征 |
| `src/hyrox/exercises/sandbag_lunge_assessment.py` | 加载正确语义模型、证据不足时拒绝判定、同前腿时间变化统计 |
| `src/hyrox/exercises/sandbag_lunge_overlay.py` | 叠加观测骨架、候选 rep 和深度文字，输出静音 MP4 |
| `src/hyrox/semantic_mlp.py` | NumPy 小网络、加权 CE、dropout、AdamW、归一化与模型读取 |
| `src/hyrox/evaluation.py` | 一对一时间匹配与 precision/recall/F1/时间误差 |

共享文件 `pose.py` 负责姿态与缓存，`geometry.py` 负责像素几何，`signals.py`
负责短插值/平滑，`features.py` 负责公共特征，`contracts.py`/`schemas.py`
负责接口与格式，`pipeline.py`/`exports.py` 负责组织分析和写文件。

## 测试

| 文件 | 检查内容 |
|---|---|
| `tests/test_sandbag_lunge.py` | 完整/不完整动作、缺失、分段、双腿特征与导出 |
| `tests/test_lunge_assessment.py` | 梯度、训练/重载、防泄漏、缺失拒绝、二分类语义与视频 |
| `tests/test_evaluation.py` | 事件不重复匹配、时间容差和指标边界情况 |

其他 shared/pipeline/Wall Ball 测试继续保留。

## 当前模型与结果文件

`results/latest_lunge/`：

| 文件或子目录 | 用途 |
|---|---|
| `README.md` | 当前试验摘要、数据限制和复现入口 |
| `model/lunge_depth_mlp.json` | 唯一保留的主模型，预先指定 seed 5810 |
| `model/labeled_dataset.csv` | 特征、人工标签、分组和 split 的训练输入快照，含排除行 |
| `model/excluded_samples.csv` | 没有参与训练/评估的样本及原因 |
| `model/predictions.csv` | 主模型逐样本预测及 yellow/green scores |
| `model/metrics.json` | train/validation/test 混淆矩阵与指标 |
| `model/training_history.csv` | 主模型逐 epoch loss |
| `model/training_manifest.json` | 训练配置、数据/code hash 等来源 |
| `model/manual_annotations.csv`、`model/annotation_source.json` | 本次训练使用的 66 行原始标签快照及来源 |
| `model/split_and_review_plan.json` | 分组方案、人工标签来源、骨架复核排除记录 |
| `model/seed_summary.csv`、`model/seed_training_history.csv` | 三个固定种子的比较摘要与 loss；另外两套模型文件已去重 |
| `model/training_and_confusion.png` | loss 和主模型混淆矩阵 |
| `current_depth_model.json` | 当前模型的相对路径、类别与 hash，便于快速定位 |
| `publication_manifest.json` | 当前保留文件的哈希及历史训练验证记录 |
| `evaluation/pose_review/*.jpg` | sl6/1、sl10/8、sl10/9 的关节点归属问题证据 |
| `example/` | sl1 完整运行和演示；来自训练视频，不是独立测试 |

`example/` 中每个文件：

- `annotated.mp4`、`preview.png`：静音演示及截图。
- `frames.csv`、`repetitions.csv`：公共逐帧/逐次数据。
- `sandbag_lunge_frames.csv`、`sandbag_lunge_repetitions.csv`：双侧 lunge 专属数据。
- `events.json`、`reliability.json`、`manifest.json`：事件/排除、覆盖率、输入与配置来源。
- `lunge_depth_proxies.csv`：逐帧双侧原始深度代理。
- `lunge_depth_assessment.csv`：逐次深度、scores、原因；red score 留空。
- `lunge_temporal_features.csv`、`lunge_temporal_summary.json`：动作时间与描述性前后变化；不等于疲劳。
- `lunge_assessment_manifest.json`、`render_manifest.json`：模型、缓存和视频渲染记录。

`evaluation/` 首次评估目录中的 `manual_annotations.csv`、`annotation_source.json`、`run_index.json`
是当时 5 视频/21 条标注及运行索引。`event_comparison.csv` 是逐次核对，
`per_video.csv` 是视频汇总，`false_positives.csv` 是误检，
`tolerance_sensitivity.csv` 是容差对照，`evaluation.json` 是评估来源记录，
`event_timeline.png`/`plot_timeline.py` 是图及生成脚本，`README.md` 是结果摘要。
当时 18 次完整动作匹配 10 次、漏 8 次，仅是 baseline 证据。

## 常用命令（仓库根目录 PowerShell）

```powershell
# 规则检测
.\.venv-hyrox\Scripts\python.exe -B src/run_shared_pipeline.py --video data/sandbag_lunges/sl1.mp4 --exercise sandbag_lunge

# 当前二分类模型和视频；确认目标人物与视角后才使用 --view-reviewed
.\.venv-hyrox\Scripts\python.exe -B src/run_lunge_assessment.py --video data/sandbag_lunges/sl1.mp4 --depth-checkpoint results/latest_lunge/model/lunge_depth_mlp.json --view-reviewed --overlay-video

# 复现训练，输出到未存在的目录
.\.venv-hyrox\Scripts\python.exe -B src/train_lunge_depth_mlp.py --dataset results/latest_lunge/model/labeled_dataset.csv --output outputs/models/lunge_reproduction --task yellow_green

# 新一轮数据准备；模板需要人工补标签和分组
.\.venv-hyrox\Scripts\python.exe -B src/prepare_lunge_depth_data.py --annotations annotations/sandbag_lunge_bottoms.csv --output outputs/lunge_labels_new

# 回归测试
.\.venv-hyrox\Scripts\python.exe -B -m pytest
```

清理与目录调整备份位于仓库外 `../.cleanup_backups/`。
代码与文档使用 Codex 辅助编写；新数据的质量标签仍需人工判断。


Video display reuses Tianyue's `wall_ball_overlay` ScorePanel, skeleton and bottom-frame counter. The panel is configured for lunge depth; Wall Ball defaults are preserved. Install `requirements-visualization.txt` for Pillow. Lunge features/checkpoints remain exercise-specific; red is not trained.
