# 选题：脑电意图不确定性下的共享自主操作

建议题目：**Risk-Aware Shared Autonomy for EEG-Guided Robotic Manipulation**。

研究目标不是仅提高离线分类分数，而是追踪不确定性如何从脑电解码传到动作决策，再传到物理任务失败；研究执行与等待的取舍，并在环境无法支持目标时保留用户意图、拒绝动作。

## 为什么选这个方向

BCI 的关键问题包括低信噪比、个体差异、跨 recording/跨天漂移、有限校准数据和离线指标无法代表在线效用。具身智能的关键问题包括部分可观测环境、感知误差、任务级决策、可靠执行以及人机之间的控制权分配。共享自主中的不确定性处理同时触及两边，而且可用公开 EEG 与 CPU 物理仿真获得可检验的结果。

| 候选方向 | 近期研究依据 | 当前适配性 | 决定 |
|---|---|---|---|
| EEG + AI copilot / 共享自主 | Lee 等，Nature Machine Intelligence 2025 | 与当前完整抓放链路直接对应 | 主方向 |
| EEG foundation model / 少样本适配 | MIRepNet；C-STEM 2026 预印本 | 有价值，但增加预训练数据重叠与训练预算问题；不能预设大模型一定更好 | 后续可替换解码器 |
| 不确定性、选择性执行、求助 | KnowNo；SPIRIT 2026；conformal UQ | CPU 即可实现，能量化错误动作与拒识代价 | 主方法线 |
| ErrP 隐式纠错 / human feedback | INTELLIMAN ErRP 数据集 | 当前 MI 数据中没有机器人反馈诱发的 ErrP，直接“合成纠错信号”不能验证生理机制 | 暂不作为已验证贡献 |
| Brain–Language–Action / VLA | 2026 BLA 预印本 | 动态映射有吸引力，但语言 token 准确率不是物理操作成功率；任务本身仅几个离散目标时不必先加载 LLM | 后续扩展，不冒充已实现 |
| 学习型低层动作策略 | 模仿学习/视觉操作 | 当前低层已可靠，优先解决误意图；否则只会更可靠地执行错误目标 | 本轮不扩大范围 |

## 一手来源与可借鉴内容

1. **Lee et al., 2025, Brain–computer interface control with artificial intelligence copilots**, Nature Machine Intelligence 7:1510–1523，2025-09-01。论文结合非侵入 EEG 与 AI copilot，并验证机器人抓放。启发：用户保留目标选择，机器人完成连续操作。本项目不复现其在线被试实验或其 CNN–Kalman 解码器。[论文](https://www.nature.com/articles/s42256-025-01090-y)

2. **Ren et al., Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners**, 2023。KnowNo 将 conformal 候选集合与求助决策结合。启发：用集合表达歧义而非强行 argmax。本项目将类似决策原则用于 EEG；数据不支持真人回答，故只实现 abstention，不把“求助后自动知道真值”作为性能增益。[作者预印本](https://arxiv.org/abs/2307.01928)

3. **Angelopoulos & Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification**, 2021 起的教程。用于核对 split-conformal 的有限样本分位数与 exchangeability 条件。本项目计算 trial 级集合，重叠窗口不视为独立校准样本；跨 run 不满足可交换性时只报告经验覆盖率。[原文](https://arxiv.org/abs/2107.07511)

4. **SPIRIT: Perceptive Shared Autonomy for Robust Robotic Manipulation under Deep Learning Uncertainty**, 2026-03 预印本。研究依感知不确定性改变自主程度。启发：意图置信度与视觉可执行性应分别检查。当前版本使用简化颜色 RGB-D，不声称复现其深度网络或触觉遥操作。[原文](https://arxiv.org/abs/2603.05111)

5. **Liu et al., MIRepNet: A Pipeline and Foundation Model for EEG-Based Motor Imagery Classification**，2025 预印本，arXiv 条目列出 Knowledge-Based Systems 2026 期刊版本。关注 MI 专用表征、通道模板与少样本适配。属于值得后续比较的解码器，不是本轮运行模型。[原文/出版信息](https://arxiv.org/abs/2507.20254)

6. **Karrenbach et al., EEG Foundation Model Improves Online Directional Motor Imagery Brain-computer Interface Control**, 2026-03-27 bioRxiv 预印本。关注在线约束下的表征与 directional MI；其被试在线任务与本项目的四种肢体 MI 不同，准确率不能直接横比。[预印本](https://www.biorxiv.org/content/10.64898/2026.03.24.714020v1)

7. **Plashchinsky, Brain-Language-Action Models: Language-Conditioned EEG for Robotics Control**, 2026-08-29 预印本。用语言改变少数脑状态与动作的映射，并报告无人机动作 token 评估。它说明“BCI × foundation model × robotics”已有直接工作，但不应将其 token 指标解读为真机任务成功。[原文](https://arxiv.org/abs/2608.28967)

8. **Zhou & Roy, Matched-Input Estimates Differ in Sign Across Architectures: Auditing EEG Foundation Models on Motor Imagery**, 2026-09-20 预印本。强调验证集锁定流程与输入预处理的公平对照；结论受其特定模型和数据集限制。启发：先建立无泄漏基线，再判断是否值得大模型微调。[原文](https://arxiv.org/abs/2609.23924)

9. **Alati, Meattini & Palli, INTELLIMAN ErRP v0**, 2025 数据集。为虚拟遥操作/操作提供错误相关 EEG，条目给出约 193 MB 下载。是未来 ErrP 研究的候选，尚未下载或使用；不能将它与本项目 MI trial 拼接后称为真实闭环。[原始数据条目](https://amsacta.unibo.it/id/eprint/8527/)

## 可检验假设

H1：独立校准的意图集合能在减少错误自主动作的同时维持有用的任务覆盖率。可能被否证：集合过大导致几乎不执行，或跨 run 漂移破坏覆盖。

H2：用 RGB-D 估计方块位置可以替代 oracle 位姿，而不明显牺牲受限场景的物理成功率。用同一组场景随机种子、深度噪声和目标缺失检查。

H3：固定信号扰动可能改变 decoder 的置信度与集合覆盖；原有校准不能无条件迁移。对合成增益/噪声压力测试单独报告，不称为真实跨天验证。

## 方法边界与可能的贡献

本轮是**复现级方法整合 + 可审计的研究原型**，不声称发明 conformal prediction、共享自主或新的 EEG 编码器。潜在可深化点是：在 recording shift 下联合决定等待时间、拒识代价与任务后果，建立不会利用目标真值泄漏的 BCI–manipulation 评估协议。

若进一步推进为论文，至少需要更多被试/独立数据集、多 session 和在线/交互实验，以及与固定阈值在相同覆盖率下的对照。现有四名新增被试只能支持小规模探索。所有这类新增数据/算力计划应先核对资源预算。
