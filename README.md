# Multi-Source School District Mining

Given a residential site and the candidate elementary schools in its district, which schools serve that site? **PACE-Zone** predicts a set of schools from enrollment policies, housing and campus locations, roads, and waterways. One site can belong to several schools.

The benchmark covers 12 districts across Shenzhen, Changsha, and Hangzhou. Each fold holds out one district and trains on the three other districts in the same city. The current release has 9,637 input sites and 8,472 verified residential groups for scoring. Its sealed predictions achieve **85.34% group Jaccard** and **81.79% exact-set accuracy**. [Evaluation report](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md) · [中文说明与 Windows 入门](README.zh-CN.md)

## Clone and run

Use Git and Python 3.12. The clone includes the three-city data, compiled model inputs, evaluation labels, sealed PACE-Zone predictions and 36 Set-TabM checkpoints. The core workflow runs from the repository root.

```sh
git clone https://github.com/1489214241/multi-source-school-district-mining.git
cd multi-source-school-district-mining
```

**Windows** (Miniforge Prompt or a PowerShell session with Conda enabled)

```powershell
conda create --yes -n school-zoning --override-channels -c conda-forge python=3.12 pycosat pip
conda activate school-zoning
python -m pip install -e ".[dev,experiments]"
python -m pytest
python -X utf8 scripts/inspect_real_case.py --district 龙华区 --name 尚峻御园
```

Conda supplies a compiled copy of the SAT solver `pycosat`. A plain Windows virtual environment needs Microsoft C++ Build Tools to compile this dependency from PyPI.

**Linux and macOS** (with Python 3.12 and a C compiler, or use the Conda setup above)

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev,experiments]"
python -m pytest
msz-inspect --district 龙华区 --name 尚峻御园
```

The example follows a Shenzhen housing development from its policy clauses to the archived Set-TabM prediction and map labels. The command `msz-demo` runs a small synthetic training-and-prediction example. [Interactive walkthrough](docs/references_and_notes/visualizations/zoning-workflow.html)

## Reproduce PACE-Zone results

Run the following commands in the activated project environment.

To score the published predictions, run the second stage directly. It checks the prediction hashes and then computes the group metrics and paired spatial bootstrap intervals. The report will be in `outputs/local-replay/`.

```sh
python -B -X utf8 scripts/run_pace_zone_stage2.py --output-dir outputs/local-replay
```

To try a model change, choose a fresh study directory. Stage 1 resumes completed folds and predictions in that directory. Stage 2 reads the same directory and writes its report to `verification/`. In Bash or Zsh use the following commands.

```sh
export PACE_ZONE_STUDY_DIR="$PWD/outputs/my-pace-run"
python -B -X utf8 -u scripts/run_pace_zone_stage1.py
python -B -X utf8 -u scripts/run_pace_zone_stage2.py
unset PACE_ZONE_STUDY_DIR
```

The [Chinese guide](README.zh-CN.md) includes the PowerShell equivalent. The archived Set-TabM and SA-SetTree reports used an earlier 7,559-group benchmark. Their scores are comparable within that cohort. [Set-TabM report](outputs/verification/评测报告.md) · [SA-SetTree report](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md)

**Which PACE-Zone run produced the headline score?** The 85.34% figure comes from rescoring the predictions in `outputs/pace_zone_final_20261203/`. The checked-in Stage 1 script matches the SHA-256 recorded for a later PACE reference run in the MGeo comparison. Both runs cover the same 9,637 sites. Their primary school sets differ at 129 sites (58 in Shenzhen, 14 in Changsha, and 57 in Hangzhou). Both prediction sets and their original seals are included. [Headline run](outputs/pace_zone_final_20261203/stage1_blind/) · [Later reference run](outputs/mgeo_calibrated_20261203/pace_reference/stage1_blind/)

## Where to make changes

| If you are working on… | Start here |
| --- | --- |
| Policy constraints and geographic evidence | [Policy compiler](src/multisource_zoning/compiler.py), [CNF solver](src/multisource_zoning/policy_cnf.py), [PACE-Zone features and scorer](src/multisource_zoning/pace_zone.py) |
| School-set predictions and evaluation | [Decoder](src/multisource_zoning/decoder.py), [Stage 1](scripts/run_pace_zone_stage1.py), [Stage 2](scripts/run_pace_zone_stage2.py) |
| Housing, schools, or policies | [Data guide](data/DATA_MANIFEST.md), [CSV catalog](data/tabular_catalog/README.md), [evaluation labels](data/gold/tabular_labels/README.md) |
| Baselines and regression tests | [Experiment scripts](scripts/), [tests](tests/) |

The optional MGeo comparison uses a separate pretrained checkpoint of about 2.34 GB. Install `.[mgeo,experiments]` and run `python scripts/fetch_mgeo_paper.py` to download it from the upstream sources. The MGeo training script uses CUDA. [Experiment instructions](docs/MGeo长沙深圳对比实验任务书_审核版_20261203.md) · [Upstream MGeo](https://github.com/PhantomGrapes/MGeo)

## Working together

Clone the repository and create a branch with `git switch -c feature/policy-parser`. After editing, run `python -m pytest`, stage the files you changed, and commit. Collaborators with write access can run `git push -u origin HEAD` and open a pull request to `main`. Other contributors can fork the repository, clone their fork, and open a pull request from it.

Project code is available under the MIT license. The data notices describe the OpenStreetMap and public enrollment sources separately. [License and data notices](LICENSE) · [Citation](CITATION.cff)
