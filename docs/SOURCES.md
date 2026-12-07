# 上游来源核验（2026-10-18）

本项目的桥接、评估和机器人任务代码独立编写，未直接合并下面的研究候选仓库。README 描述不等于本机验证；本机运行结果见 `outputs/` 和 `RESULTS.md`。

| 来源 | 核验内容 | 本项目用途 |
|---|---|---|
| [roeiyanku/eeg-motor-imagery-classification](https://github.com/roeiyanku/eeg-motor-imagery-classification) | README 有 mock-stream、replay-live、CSP/FBCSP/Riemannian；原数据需另备 | 架构参考；未复现其准确率，不把其 4-class 2a 模型用于 PhysioNet |
| [dgkagkan/robotic_arm_ros2](https://github.com/dgkagkan/robotic_arm_ros2) | README 要求 Ubuntu 24.04、Jazzy、Harmonic、MoveIt2，声明颜色选择抓放 | 后续 ROS2 候选；当前服务器无 ROS2，不宣称已部署 |
| [God-Official/DofBot-PickNPlace](https://github.com/God-Official/DofBot-PickNPlace) | 提供 Humble/仿真抓放项目 | 备选，本轮未部署 |
| [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) | 64 channels、160 Hz、run-dependent T1/T2；公开 EDF 与 SHA256 | 实际使用 S001 的六个 imagery runs |
| [MNE CSP 官方示例](https://mne.tools/stable/auto_examples/decoding/decoding_csp_eeg.html) | 运动想象数据 CSP + LDA 示例 | 使用 MNE 的 CSP 实现，自行指定因果滤波与按 run 隔离的协议 |
| [Bullet 官方源码](https://github.com/bulletphysics/bullet3) | PyBullet 物理引擎与自带 Panda 资产 | 实际物理仿真后端；使用发行包中的模型与许可证 |

PhysioNet 数据许可证：Open Data Commons Attribution License v1.0。数据不随项目源码提交；下载 manifest 保留官方 URL、字节数和 SHA256。

引用数据集：Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P

原始系统论文：Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. IEEE TBME 51(6):1034–1043, 2004.

原对话中“已有 Humble 环境”“熟悉 MoveIt”并不是本机检查得到的事实；当前方案没有依赖这些假设。原建议中“几十行 bridge”只描述映射接口，不能替代数据协议、部署、门控、物理抓取和端到端评估。
