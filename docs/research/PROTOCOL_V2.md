# V2 冻结实验方案

冻结于新受试者测试结果读取之前。S001 已经观察过，只用于开发；S002–S005 是预先固定的新确认队列，不按表现换人。仍是小样本工程研究，不声称发表级新方法。

研究题目：Risk-aware shared autonomy for EEG-guided manipulation under intent and perception uncertainty（脑电意图与感知不确定性下的风险感知共享自主操作）。

问题：校准预测集合能否降低错误自主动作？代价是多少覆盖率和等待时间？颜色 RGB-D 定位能否替代仿真物体真值？环境不可执行时系统能否避免动作，并且不把“不可能目标”偷偷改成另一个目标？

数据：每人 R04/06 训练（30 trials），R08/10 校准（30），R12/14 测试（30）。S001 开发时可观察其校准 split，但不再将其测试称为新测试。训练窗口不能泄漏到校准/测试。所有主体模型每人独立拟合，因此这是跨 run 的多受试者评估，不是零样本跨受试者迁移。

固定模型：旧 CSP-LDA；正则协方差的 log-Euclidean 特征 + logistic regression（C=1）；filter-bank CSP + shrinkage LDA（8–12,12–18,18–26 Hz）。新模型只用训练 split 拟合，校准 split 只计算集合阈值。不得用新受试者测试选择模型或超参数。

主控制对照：
1. CSP + 原两窗口 0.65 gate（相同30个训练trial，非历史60trial结果）。
2. 各模型 terminal mean argmax（不拒识）。
3. 各模型 terminal mean max probability >=0.65。
4. 各模型 split-conformal LAC，alpha=0.2；预测集合恰含一个意图才执行。

辅助 alpha sweep: 0.1/0.2/0.3，全报告，不选最优重新报主结果。校准分数 1-p(true)，分位秩 ceil((n+1)*(1-alpha))，超出 n 时阈值为 +infinity。不对同一 trial 的重叠窗口当独立校准样本。四个窗口的概率均值构成单个 trial 的输出，终止于4 s。Conformal 的理想覆盖条件是 exchangeability；跨 run 存在分布漂移，必须报告实际 coverage，不宣称无条件保证或条件错误率上界。

指标：分类 accuracy/balanced accuracy、Brier、集合覆盖与平均大小、动作覆盖率、错误动作/all trials、错误动作/accepted、正确动作/all trials、决策延时；home 与 pick 分开；按人报告并计算等权平均。主要避免以大量拒识换取表面高准确率却不报告有效任务数。

机器人：保留原场景，新增 CPU RGB-D 颜色检测、深度反投影、缺失目标拒绝；下层用观测位置而不读物体真值选择抓取点，真值仅物理结果评分。比较 oracle 与 vision，位置噪声/不可见目标作为有标注的模拟压力测试。环境检测不能访问 EEG 真值；不可行时 abstain，不重归一化概率改选另一个物体。

真实 EEG 物理评估：新队列所有测试 trial，在预先固定 logcov 解码器下比较 argmax 与集合 singleton 指令；同一 subject/trial 的同一命令共享确定性物理执行结果以减少重复计算，完整写明缓存。所有执行的指令必须有实际物理结果，不把分类正确等同抓取成功。

不做：下载大模型、GPU训练、伪造 ErrP、拼接不同人的录制 EEG 冒充交互闭环、对测试集反复调参。BC/扩散策略、真人纠错、跨受试者迁移是后续独立问题。

附加压力测试（在新队列结果产生前固定）：logcov 模型和校准阈值保持不变，在原测试信号上施加每个受试者固定的独立通道增益 exp(N(0,0.25²)) 与标准差为各通道原始标准差 0.25 倍的白噪声，种子 700+subject。这是合成传感器扰动，不是真实跨天/跨设备实验；主要观察 set coverage 与 wrong-action rate 是否恶化，不用于重调模型。

## 后续探索记录（不属于上述冻结主实验）

看到 S002–S005 的主结果后，观察到 singleton 覆盖过低。因此增加固定总60个trial的训练/校准预算消融：校准取 R08、R10 各最后 0/5/10/15 个完整 trial，剩余 R04/06/08/10 trial 训练；测试仍为 R12/14。模型固定 CSP 和 logcov，不再搜索参数。这些结果只能用于解释预算代价，属于复用已观察测试集的探索，不得宣称新的独立验证或选择“最优预算”的确认结论。
