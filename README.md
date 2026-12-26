<div align="center">

<a href="https://wade-eda.pages.dev/"><img src="assets/readme-wordmark.svg" alt="WADE" width="960"></a>
<p><strong>Learning User Intent for Interactive Data Exploration</strong></p>

**[Visit the Project Website ↗](https://wade-eda.pages.dev/)**

[Method](#method) · [AEWO](#aewo) · [Installation](#setup) · [Data Preparation](#data) · [Run Experiments](#experiments) · [Generalization](#generalization) · [Weights](#weights)

</div>

## 📌 Overview

WADE learns a **terminal reward and stepwise feedback** from expert comparisons of exploration trajectories. We apply it to PPO and Qwen3.5-9B on the SDSS Galaxy table and refresh feedback once halfway through training.

<a name="method"></a>
## 🧩 Method Overview

<p align="center">
  <img src="assets/method-loop.svg" width="688" alt="An expert LLM judge compares Galaxy exploration trajectories. WADE fits a trajectory reward and uses terminal and stepwise feedback to refine PPO and Qwen.">
</p>

<a name="aewo"></a>
## ⚡ Adaptive Exploration Workload Optimizer (AEWO)

AEWO groups ready queries over the same population and measure into a **frontier**. It can reuse a cached aggregate, roll it up to a coarser grouping, or share a scan across compatible queries. Each trajectory receives only its own result.

<p align="center">
  <img src="assets/aewo-flow.svg" width="800" alt="Three queries enter a frontier. One uses a cached roll-up, while two share one scan. Each receives a separate result.">
</p>

AEWO uses the current and recent frontiers to **choose what to cache and which scans to share** under a memory budget. As the workload changes, it updates only the affected optimization components.

<a name="setup"></a>
## ⚙️ Installation

From the repository root, use Python 3.11 or 3.12 and Bash (Git Bash on Windows):

```bash
python -m pip install -e '.[dev]'
python -m pytest -q rl-agents/tests llm-agents/grpo/test_grpo.py
```

<a name="data"></a>
## 📦 Data Preparation

Restore the Galaxy table (2,616,449 rows), verify its checksum and make it available to both agents:

```bash
set -e
mkdir -p evaluation/galaxy
cat evaluation/galaxy_parts/galaxies.tar.gz.a{a,b,c,d,e,f} | tar -xz -C evaluation/galaxy
echo '4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072  evaluation/galaxy/galaxies.csv' | sha256sum -c -
for agent in rl-agents llm-agents; do
  mkdir -p "$agent/data/galaxy"
  cp -n evaluation/galaxy/galaxies.csv "$agent/data/galaxy/galaxies.csv"
done
```

<a name="experiments"></a>
## 🚀 Run Experiments

### ⏱️ AEWO · Galaxy replay

Replay **50 trajectories × 20 queries** at concurrency 4, 8 and 12. The [replay script](evaluation/run_aewo.py) checks exact caching and AEWO against independent execution. The [paired ablations](evaluation/paired_aewo.py) isolate frontier formation, joint optimization and incremental updates.

```bash
PYTHONHASHSEED=0 python evaluation/run_aewo.py output/replay --suite replay
PYTHONHASHSEED=0 python evaluation/paired_aewo.py output/paired
```

[Optimizer](src/kreda/envs/aewo.py) · [Replay inputs and archived runs](evaluation/aewo-execution-ablation.zip)

### ⚖️ Pairwise judging

New runs use the [public prompts and dataset criteria](src/kreda/rl/prompts.py). Each side is scored on a quantitative comparison, sample support, comparability and a further check. The [scorecard check](src/kreda/rl/judge_result.py) verifies the decision against the reported scores, not the underlying scientific judgment. Both presentation orders are evaluated. Inspect `system_prompt.txt` and `manifest.json` in the prepared materials. Archived labels were not rescored.

### 🎯 RL agent · PPO

Train each policy for **204,800 interactions per seed** (seeds 0–4). PPO + WADE fits feedback before training and refreshes it at step 102,400. Each round starts with 500 candidate pairs: 250 share the first 5 decisions and 250 share the first 10. After deduplication, up to 10% of the remaining pairs are replaced with cross-prefix comparisons, in the training split only. Evaluation uses 20 sessions per seed and 20 decisions per session. Across the five seeds, the final evaluation covers 100 trajectories per policy.

Start with an empty `rl-agents/output/release-zero` or pass the same new `--output` directory to every stage. The runner enables AEWO automatically. Export `KREDA_JUDGE_API_KEY` and set `JUDGE_BASE_URL` to a judge endpoint supporting `gpt-6.2-sol` (omit `/chat/completions`). Set `MAX_CALLS` per round: each pair needs two judgments (up to 1,000 calls before retries).

Before each `fit`, check `ppo/<round>/expert/summary.json` under the output directory. If `missing` is nonzero, rerun that round's `label`, increasing the cumulative limit if exhausted. Both orders must support the same winner with verifiable citations; fitting needs accepted pairs in both training and validation.

```bash
run() { python rl-agents/run_five_seeds.py cpu "$@" --method ppo; }
label() { run label --round "$1" --base-url "$JUDGE_BASE_URL" --max-calls "$MAX_CALLS"; }
run prepare
label initial
run fit --round initial
run midpoint
run refresh
label refresh
run fit --round refresh
run refine
```

For plain PPO, use `run controls`. The runner also supports A2C, DQN and REINFORCE (`cpu`), and DORA and ATENA (`native`). The WADE transfer experiments use A2C, DORA and ATENA.

### 🤖 LLM agent · Qwen3.5-9B

**Local checks.** Verify the archived feedback inputs and the released adapter without a judge or NPU. To refit the reward and potential models, append `--fit <new-output-directory>` to either Python command, using a separate directory for each round.

```bash
python llm-agents/supervision/initial-fit/initial.py
python llm-agents/grpo/phase-two/midpoint.py
bash llm-agents/evaluation/final50/launch.sh --check-only
```

**Training and evaluation.** Install `python -m pip install -e '.[llm]'` and download the pinned [Qwen3.5-9B base model](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). The training launchers assume the original Ascend server layout (Docker, CANN, `torch_npu`, named containers and mounts under `/root/.cache/modelscope/wade`). These are not provisioned by the repository.

For GRPO + LoRA + WADE, prepare initial feedback via `llm-agents/supervision/` using the archived inputs. Phase one checks the scorer hashes in `boundary.py`. Run `bash launch.sh` from `llm-agents/grpo/phase-one/` for groups 1–16. Phase two requires the group 16 checkpoint and training state, not just the released adapter. From the repository root, run `bash llm-agents/grpo/phase-two/launch.sh fit` with the archived midpoint feedback, then `bash llm-agents/grpo/phase-two/launch.sh train` after the fit container exits successfully. Training uses rank-4 LoRA and 32 groups of four 20-decision trajectories (2,560 decisions).

To evaluate the released adapter for 50 matched sessions of up to 20 decisions, export `WADE_BASE_MODEL` (local base model directory) and `WADE_IMAGE` (local vLLM Ascend Docker image), then run `bash llm-agents/evaluation/final50/launch.sh`. Set `WADE_NPU` if the device is not 5 and choose a new `WADE_OUT` directory for repeat runs.

Comparisons include frozen Qwen3.5 (0.8B, 4B and 9B), Gemma 3 4B IT, DeepAnalyze-8B and Qwen3.5-9B trained with execution feedback. Reward ablations compare fixed WADE feedback with curiosity and ATENA-style rewards.

<a name="generalization"></a>
## 🌐 Cross-Dataset Generalization

### 🌲 RL · UCI Covertype

[Covertype ZIP](https://archive.ics.uci.edu/static/public/31/covertype.zip)

<details>
<summary>Reproduce the RL experiment</summary>

Run from the repository root with `covertype.zip` and fresh output paths. Export `KREDA_JUDGE_API_KEY`, `JUDGE_BASE_URL`, `MAX_CALLS` and `ATENA_PY` (the Python executable in the [ATENA environment](src/kreda/baselines/atena-runtime.txt)).

```bash
set -e
python -m evaluation.generalization.prepare \
  covertype covertype.zip output/cover-data
for phase in train train-a2c train-dora train-atena \
             controls blind blind-refined; do
  bash evaluation/generalization/run.sh rl "$phase" \
    output/cover-data output/cover-rl
done
```

</details>

### 🚕 LLM · NYC HVFHV

[January 2024 trips](https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-01.parquet) · [Taxi zones](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)

<details>
<summary>Reproduce the LLM experiment</summary>

Run from the repository root with both files and fresh output paths. Export `KREDA_JUDGE_API_KEY`, `JUDGE_BASE_URL`, `MAX_CALLS` and `QWEN_9B` (the pinned base model directory). Controls also require `QWEN_4B`, `QWEN_08B`, `GEMMA_4B` and the [DeepAnalyze service](llm-agents/tools/kreda_llm_pilot/native_probe.py).

```bash
set -e
python -m pip install -e '.[llm]'
python -m evaluation.generalization.prepare hvfhv \
  fhvhv_tripdata_2024-01.parquet output/hv-data
for phase in train controls blind; do
  bash evaluation/generalization/run.sh llm "$phase" \
    output/hv-data output/hv-llm
done
```

</details>

<a name="weights"></a>
## 📁 Data and Weights

- **RL weights.** Load the `policy.pth` for the desired training seed (0–4). [Download PPO policies](weights/WADE-RL-EDA-PPO-weights-only.zip)
- **LLM weights.** Load the adapter on the pinned Qwen3.5-9B base model listed above. The archive contains only the adapter. [Download LoRA adapter](weights/WADE-LLM-EDA-GRPO-LoRA-weights-only.tar.gz)

- **Expert review inputs:** [RL trajectories](rl-agents/main-method-expert-trajectories/) and [LLM trajectories](llm-agents/main-method-expert-trajectories/) contain 500 and 1,000 pairs per round, respectively, for both initial and midpoint supervision. Both LLM rounds include the training archives and labels.
- **Evaluation records:** [Blind judgment and Galaxy distribution-shift scores](trajectory-data/) 
- **Shifted Galaxy table:** [Data, sampling script and manifest](evaluation/galaxy_shift/) for a 523,290-row subset. The share of bright galaxies rises from about 50% to 75% to test frozen agents under a change in brightness distribution.
