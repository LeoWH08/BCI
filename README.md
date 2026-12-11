# EEG-Guided Robotic Manipulation

A BCI semester engineering project: recorded motor-imagery EEG selects an object, and a Panda controller performs RGB-D-guided pick-and-place in a physics simulator. We investigate why intent errors cause task failures, then compare rejection, temporal evidence accumulation, personal output calibration, and cross-day decoder updating.

**[Read the complete project report (PDF)](report/main.pdf)** · [LaTeX source](report/main.tex) · [Final experiment protocol](docs/research/PROTOCOL_OPENBMI_FULL.md) · [Final results](outputs/openbmi_full/RESULTS.md)

## Report organization and presentation

The concise seven-page report follows the course grading rubric and includes a conclusion and team collaboration section. The presentation outline is deliberately separate from the detailed report: **[one-page presentation takeaways](report/presentation_takeaways.pdf)** ([LaTeX](report/presentation_takeaways.tex)). It covers the problem and motivation, brief prior work, brief approach, main results, and closing takeaways. This is a compact summary; the timed ten-minute deck is linked below.

**Full ten-minute presentation:** [revised editable PPT](presentation/BCI_presentation_revised_10min.pptx), [PDF preview](presentation/BCI_presentation_revised_10min.pdf), and [speaker script](presentation/Speaker_Script_revised_10min.md). This version has 12 presentation slides and no backup pages. It explains the algorithms and failed hypotheses, includes a dedicated improvement-path slide and a quantitative conclusion, and contains about 1,200 spoken words with a rehearsal target of 9:40. Original and earlier concise versions are retained. Build with `python presentation/build_revised.py` using python-pptx; embedded notes include slide times and four-speaker assignments, without delivery directions or source sections.

| Report criterion | Points | Where to find it |
|---|---:|---|
| Problem definition and motivation | 10 | Section 1 |
| Literature review | 10 | Section 2 |
| Data and signal-processing approach | 10 | Section 3 |
| Machine-learning approach | 10 | Section 4 |
| Experimental design | 10 | Section 5 |
| Validation / data-leakage strategy | 10 | Section 6 |
| Results | 20 | Section 7 |
| Discussion | 15 | Section 8 |
| Technical writing and organization | 5 | Consistent definitions, captions, references, evidence appendices, and Section 9 Conclusion |

The report focuses on the problem, related work, methods, evaluation boundaries, main results, and takeaways. Detailed development records, per-user results, and reproducibility materials remain in the repository rather than report appendices. The main results distinguish EEG classification, correct/wrong/abstained decisions, and measured robot execution.

## Main result: complete 54-user OpenBMI cohort

Users 01–36 select methods/hyperparameters; users 37–54 provide independent confirmation. Each user has a separately trained decoder. All 200 first-day trials are used for initial training, all 100 second-day training trials are available for adaptation, and all 100 second-day test trials remain held out. The final score is on **18 users / 1,800 trials**, not on all 54 users.

| Method (no abstention) | Accuracy |
|---|---:|
| First-day model, 200 training trials | 63.50% |
| Personal temperature/class-bias calibration, 200 + 100 | 65.94% |
| Decoder update plus calibration, 250 + 50 | 68.39% |
| Retrain using all 300 non-test trials | **70.39%** |

Retraining improves unconditional accuracy by 6.89 percentage points. This changes both sample count and recency, so the experiment does not isolate their causal contributions. Gated policies trade correct commands against wrong commands and abstentions; they should not be compared using accepted accuracy alone. Earlier four-user gains did not consistently survive a 30-user extension; the report includes those negative results.

The 1,800 OpenBMI trials are **EEG decision evaluations**, not 1,800 measured robot executions. Earlier PhysioNet cohorts have measured simulated physical outcomes. The implementation uses cued recorded-EEG replay. The new demonstration below also connects an actual held-out OpenBMI prediction to a measured robot rollout; it does not use live acquisition or concurrent interactive EEG control.

## Watch the robot execute

- **[Robot pick-and-place video](presentation/media/robot_pick_place.mp4):** a fixed red target command, independent of EEG, demonstrates the autonomous motion controller.
- **[Recorded EEG → robot video](presentation/media/eeg_to_robot_demo.mp4):** the saved decoder predicts blue from S037's first held-out Day 2 trial, then the robot grasps that cube and places it in the yellow destination. Both physical execution and the intended target match succeed in this example. It is the first confirmation user and first test trial, selected without filtering for correctness.

Both videos play at the recorded simulation rate. The controller locates the cube with RGB-D observations, then performs approach, finger closure, lift, transfer, release, and retreat. The cube moves through simulated contact and friction. The EEG module selects the target; the motion routine is a separate controller. This demonstrates system integration, rather than a learned robotic policy or a new cohort-wide success estimate. Slide 2 of the revised PPT embeds the EEG-to-robot video; the PDF displays its poster frame.

[Rollout evidence and predictions](presentation/media/robot_demo_manifest.json) record the model hash, window scores, physical contacts, lift height, and final position. To reproduce, run `PYTHONPATH=src python scripts/record_robot_demo.py --workspace /path/to/EEGcontrol` in the project environment, with the cached S037 EEG and saved decoder available in that workspace. The presentation camera changes only rendering; control and physics use `src/eegcontrol/robot.py` unchanged.

![Main accuracy results](report/figures/final_accuracy.png)

## Repository contents

- `src/eegcontrol/`: causal EEG processing, decoders, calibration, decisions, RGB-D perception, and Panda manipulation.
- `scripts/`: data acquisition, fixed experiments, audits, plots, and replay demos.
- `tests/`: 28 checks covering causal boundaries, calibration, trial-level splits, and physical interfaces.
- `outputs/`: checked-in trial predictions, summaries, fixed protocols, audits, plots, and short demos. Models and raw EEG are omitted.
- `docs/research/`: stage-specific protocols/results; historical conclusions should be read alongside later extensions.
- `report/`: complete English report, LaTeX, figures, generated tables, and paired accuracy intervals.

## Set up

Use Python 3.10 or 3.11. Install the recorded environment or the project dependencies:

```bash
python3.10 -m venv .venv310
.venv310/bin/python -m pip install -r requirements.lock.txt
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv310/bin/python -m pytest -q
```

`requirements.lock.txt` records the original experiment environment; the project also declares its direct dependencies in `pyproject.toml`. Plotting and testing require matplotlib and pytest, respectively. `scripts/run.sh` and the experiment runners use a local `.venv310` and bound numerical-library threads.

## Rebuild the report without downloading EEG

```bash
.venv310/bin/python report/build_assets.py
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The build reads checked-in output JSON, so report figures/tables can be regenerated without raw recordings or a GPU. See `report/paired_accuracy_differences.json` for descriptive paired-user bootstrap intervals. The PDF is already included.

## Reproduce the full OpenBMI experiment

```bash
bash scripts/run_openbmi_full.sh
```

The complete source dataset represents about **64.85 GB of downloads**, not including any retries. The runner handles one raw file at a time, verifies its official MD5 and local SHA256, extracts the necessary windows, validates cache read-back, and then deletes only its own downloaded raw file. The complete cache is about 764 MB. It refuses to proceed with inadequate free space or files exceeding its caps. Obtain datasets from their original sources and follow their licenses. No raw EEG is redistributed here.

The repository already contains frozen results. The runner reuses completed stages rather than silently overwriting confirmation outputs. To perform a fresh independent rerun, create a separate checkout and move its checked-in `outputs/openbmi_full` directory aside before starting; do not edit thresholds using the old confirmation labels. Never run two copies of a downloader against the same incoming directory.

The data-free publication checkout passes 26 tests and skips the two checks that explicitly require downloaded PhysioNet recordings. The original data-equipped workspace passed all 28; see `outputs/openbmi_full/tests.log` and `outputs/release_tests.log`.

OpenBMI scripts and raw-cache audits require the downloaded cache. Report generation and reading saved decision results do not. Original source files were removed after extraction; the cache supports these analyses but is not a lossless archive of the entire recordings.

## Run the original robot prototype

```bash
.venv310/bin/python scripts/download_eeg.py
bash scripts/run.sh train
bash scripts/run.sh evaluate
bash scripts/run.sh robot-bench --seeds 10
```

The original CLI uses four-class PhysioNet imagery and defaults to oracle target positioning. The later research scripts use RGB-D, with separate output directories. See [research commands](docs/research/RUN.md), [temporal protocol](docs/research/PROTOCOL_TEMPORAL.md), and [personalization protocol](docs/research/PROTOCOL_PERSONALIZATION.md).

## Demos and result boundaries

- [RGB-D selected pick](outputs/research/demo/first_accepted_pick.mp4)
- [Ambiguous-intent abstention](outputs/research/demo/first_abstention.mp4)
- [Personalized PhysioNet replay](outputs/personalization/demo/S010_first_accepted_pick.mp4)
- [Original correct-intent example](outputs/demo/trial_01_red.mp4)
- [Original wrong-intent example](outputs/demo/trial_02_red.mp4)

The robot uses real simulated finger contacts and friction, with hand-designed stages and inverse kinematics. Scenes contain known-size colored cubes, a fixed destination, and no obstacles. ROS 2, Gazebo, MoveIt 2, learned low-level policies, real robot deployment, and asynchronous user control are not implemented. A successful physical grasp of the wrong target is an intent failure.

## Data and research references

- [PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/): four-class across-run engineering experiments; class groups occur in different run paradigms.
- [OpenBMI paper and dataset](https://doi.org/10.1093/gigascience/giz002): uniform binary imagery across two days; the complete 54-user cohort is the final benchmark.
- [Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html), [motor-imagery uncertainty](https://arxiv.org/abs/2507.07511), [coadaptive calibration](https://doi.org/10.1162/NECO_a_00089), and [reject option](https://doi.org/10.1109/EMBC.2017.8037479).

This repository is a course-project research artifact. It reports a tested prototype and empirical improvements, with the limitations and failed hypotheses preserved.
