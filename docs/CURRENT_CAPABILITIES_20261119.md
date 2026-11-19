# 仓库功能梳理（2026-11-19）

本次通过本机 Git 成功读取远程分支。GitHub 连接器对私有库返回 404，
不能把连接器访问失败解释为仓库不存在。以下区分代码检查与历史实验报告。

## 分支状态

- `origin/main`：`f0c1b2e`，已合入 Sandbag Lunge baseline。
- `origin/feature/wall-ball-baseline`：`6807cb7`，含队友最新 Wall Ball 扩展，尚未合入 main。
- 本次本地开发分支：`feature/sandbag-lunge-assessment`，从上述 main 创建。
  原来的人工标注、评估脚本和结果均保留。未整体合并队友分支，避免混入无关修改。

## 远程库中已有功能

| 部分 | 功能 | 状态与限制 |
|---|---|---|
| 公共输入 | 视频或原始 NPZ 缓存，MediaPipe 提取，缓存哈希、配置验证 | main 已实现；原始缺失值与 visibility 保留 |
| 公共特征 | 像素空间双侧膝/髋角，有限短缺失插值、分段平滑 | main 已实现；不能消除视角投影误差 |
| 公共接口 | 动作模块注册、统一区间与 CSV/JSON、补充表验证、provenance | main 已实现；公共 validity 默认 unverified |
| Wall Ball baseline | 最低点、动作周期、ROM、阶段时间与专属特征 | main 已实现；不等于实际比赛 Valid/No Rep |
| Sandbag Lunge baseline | 双侧膝角周期、前腿代理、双侧 ROM、可靠性与排除原因 | main 已实现；现有 5 视频标注评估召回率 55.6%，仍漏检 |
| Wall Ball 深度 MLP | 6→8→4→3，足够/可接受临界/不足；显式 checkpoint 启用 | 队友分支；已发布 v3 权重、157 行标签特征与结果 |
| Wall Ball 判定组合 | MLP、人工复核、球轨迹证据按 rep ID/最低点关联 | 队友分支；project 与 strict 判定分开，证据缺失仍 Unverified |
| 球轨迹辅助 | 图像模板等跟踪、目标区域、可能接触与轨迹回落证据 | 队友分支；不是通用球检测器，轨迹回落不能证明物理碰撞 |
| 演示输出 | 逐次评分 CSV、骨架与计数/深度视频叠加 | 队友分支，`results/latest_wall_ball/` 有发布示例 |
| 姿态恢复实验 | Penn Action 数据处理、插值 baseline、Direct/Residual TCN、Fit3D 适配 | 队友分支的离线研究；未接入默认生产路径 |
| 摄像机视角 | 实验计划 | 尚非已验证的视角校正功能 |
| Burpee Broad Jump | schema 中预留标识 | 两个已检查的远程分支都没有实际 detector |
| 整体 AQA / 疲劳 | 动作质量随时间与协调性分析目标 | 尚无已验证的整体评分器或生理疲劳模型 |

## 队友 MLP 的已核实设计

`wall_ball_depth.py` 用最低点前后各 0.20 秒的 hip/knee/torso 深度代理，
选侧后取 6 个统计特征，输入 107 参数网络，训练集专用归一化。
红黄边界的 0.03 分数差来自 Wall Ball 人工校准，不能直接移植到 lunges。
yellow 是语义上的可接受临界深度；unknown 是独立的 Unverified。

`docs/DEPTH_MLP_V3.md` 和发布 config 记录 147 训练样本（129 green、9 yellow、9 red）
及 10 个全部 green 的 holdout。该 holdout 不能证明 red/yellow 泛化，
也不是已保证的跨人测试。本次检查了代码与这些记录，未在本机重新训练队友模型。

队友 TCN 文档报告：Direct TCN 不如插值；Residual TCN 对长缺失角度有改善，
但短缺失可能恶化，整体位置误差没有改善，因此保持默认生产姿态不变。
这是有记录的实验结论，不应报告成已上线的姿态增强。

## 本地已有、此前尚未提交的评估

`annotations/sandbag_lunge_bottoms.csv` 保留用户 18 次完整、3 次不完整动作。
`src/evaluate_lunge_baseline.py` 对最低点做一对一 temporal matching。
`results/sandbag_lunge/baseline_evaluation_20261030/`：±0.25 秒下匹配 10、漏检 8、误检 0，
匹配事件 MAE 0.0667 秒。这是开发片段的 bottom-event 评估，不是整体 AQA 准确率。

## 本次新增

见 [Lunge 深度 MLP 与时间指标说明](LUNGE_DEPTH_MLP.md)：
标注模板准备、小型 MLP 训练/推理、缺失证据拒绝判定、逐次深度输出、
同前腿分组的描述性时间变化，以及可选静音骨架视频。
同日后续已读取用户新增标注，并训练 yellow/green pilot（`results/latest_lunge_binary/`）。
仅 24 个训练样本，其中 1 个 yellow；red 未训练，独立 validation/test 只有 green。
这是训练链路试验，未建立可靠分类或整体 AQA 的泛化结论。

## 来源

- main `f0c1b2e` 和队友分支 `6807cb7` 的 Git source tree。
- 队友分支：`docs/DEPTH_MLP_V3.md`、`results/latest_wall_ball/README.md`、
  `model/config.json`、`docs/TCN_VALIDATION.md`、`docs/RESIDUAL_TCN_VALIDATION.md`。
- 本地已保存的 lunge 人工标注与 baseline 评估输出。
