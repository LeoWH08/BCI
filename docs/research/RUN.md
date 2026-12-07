# V2 复现入口

从项目根目录运行。依赖与v1一致，无需新增大包或GPU。

```bash
cd /mnt/check/wenhan/EEGcontrol
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/tmp"

# 四名固定受试者，已有文件会校验并复用
.venv310/bin/python scripts/download_cohort.py

# 冻结协议的三模型、四受试者与门控对照
scripts/research.sh --subjects 2 3 4 5

# 所有120个测试trial的RGB-D物理执行
.venv310/bin/python scripts/research_physics.py

# Oracle vs RGB-D，深度噪声、目标缺失；审计实际执行观测误差
.venv310/bin/python scripts/vision_bench.py
.venv310/bin/python scripts/check_vision_evidence.py

# 合成传感器漂移；后验探索性校准预算实验
.venv310/bin/python scripts/stress_eeg.py
.venv310/bin/python scripts/calibration_budget.py

# 固定选择规则的一个执行录像和一个拒识录像
.venv310/bin/python scripts/research_demo.py

.venv310/bin/python -m pytest -q
```

这些命令会重新生成对应 `outputs/research/` 文件。保留现有实验时先复制该输出目录。`scripts/research.sh --output ...` 可以单独更改模型输出；其他研究脚本使用固定的 `outputs/research`，因此应从同一目录运行，不应假设它们自动读取自定义模型目录。

v1 CLI 增加可选RGB-D：

```bash
scripts/run.sh evaluate --perception rgbd --output outputs/v1_rgbd
scripts/run.sh robot-bench --perception rgbd --output outputs/v1_rgbd_robot
```

默认仍为oracle以保留v1行为。V2独立脚本明确指定RGB-D。

源码入口：`decoders.py`、`uncertainty.py`、`perception.py`、`research.py`。所有新的研究工件保存在 `outputs/research/`，v1模型与指标保持原状。
