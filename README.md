# Multi-Source School District Mining

Which elementary schools serve a given site? **PACE-Zone** predicts a set of schools from enrollment policies, housing and campus locations, roads, and waterways. Each Shenzhen district has its own candidate directory. The four Changsha districts share the same 251-school directory.

The benchmark covers four districts in Shenzhen (龙华, 龙岗, 光明, 坪山) and four in Changsha (天心, 芙蓉, 雨花, 开福). Each fold holds out one district and trains on the other three in that city. Of 5,978 public input sites, 5,909 have verified school assignments across **5,807 groups** (2,045 in Shenzhen and 3,762 in Changsha).

**PACE-Zone vFinal** achieves **86.28% group Jaccard** and **4.20% Jaccard AURC**. Exact-set accuracy averages **82.12%** when each group contributes its fraction of correctly predicted sites. All sites were correct in **4,765 of 5,807 groups (82.06%)**. Every prediction was nonempty and satisfied the encoded hard constraints. [Evaluation report](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md) · [中文说明与 Windows 入门](README.zh-CN.md)

The two-city model combines de-magic-numbered public policy & 3D bridge/tunnel corridor compilation (zero-leakage soft-vs-hard exclusion stratification, unified `(1.0, 0.0)` hard policy anchor pool, and single-scale `600 m` barrier-exponential reachability gate `psi_q = 1 - exp(-m_reach / tau_0)`), three-branch synchronized-censoring `XGBoost` school scoring (`0` anchor-column splits in `AnchorFree+Geo`, with continuous `L-BFGS-B` context gating `(tau_0, beta_geo)` and spatial-hole censoring alignment on source districts), and a learned structured set-energy decoder (`B = 10`, `K = 16`, parameter-free conjugate Empirical-Bayes local cardinality calibration, and all 8 energy weights learned on the 3 source districts per fold via `L-BFGS-B` with source-calibrated closed/open rule confidence). [Method figure](docs/figures/fig1_pace_zone_sz_cs_en.pdf)

The paper supplement includes the 72 weights, compiled inputs, sealed predictions and scoring code. The verification record lists the archive SHA-256 and the results of a replay from the extracted ZIP. [Download the verified ZIP (296 MiB)](https://github.com/1489214241/multi-source-school-district-mining/releases/download/pace-zone-vfinal-sz-cs-5807/PACE-Zone_SZ-CS_5807.zip) · [Verification record](outputs/submission_sz_cs/reproduction_check.json)

## Clone and run

Use Git and Python 3.12. The clone includes the two-city data, compiled model inputs, evaluation labels, sealed PACE-Zone predictions, **72 deterministic PACE-Zone `.ubj` boosters** (`checkpoints/pace_zone/`, 2 cities x 4 folds x 3 branches x 3 seeds), and 24 historical Set-TabM baseline checkpoints. The core workflow runs from the repository root.

```sh
git clone https://github.com/1489214241/multi-source-school-district-mining.git
cd multi-source-school-district-mining
```

**Windows** (Miniforge Prompt or a PowerShell session with Conda enabled)

```powershell
conda create --yes -n school-zoning --override-channels -c conda-forge python=3.12 pycosat pip
conda activate school-zoning
python -m pip install -e ".[dev]"
python -m pytest
python -X utf8 scripts/inspect_real_case.py --district 龙华区 --name 尚峻御园
```

Conda supplies a compiled copy of the SAT solver `pycosat`. Installing `.[dev]` includes PyTorch and XGBoost. Use `.[dev,experiments]` for the optional LightGBM and CatBoost baselines. A plain Windows virtual environment needs Microsoft C++ Build Tools to compile `pycosat` from PyPI.

**Linux and macOS** (with Python 3.12 and a C compiler, or use the Conda setup above)

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
msz-inspect --district 龙华区 --name 尚峻御园
```

The example follows a Shenzhen housing development from its policy clauses to the sealed PACE-Zone prediction and map labels. The command `msz-demo` runs a small synthetic training-and-prediction example. [Interactive walkthrough](docs/references_and_notes/visualizations/zoning-workflow.html)

## Reproduce PACE-Zone results

Run the following commands in the activated project environment.

First, verify the Stage-0 data contracts (locked 5,807-group denominator, catalog row counts and SHA-256, source-supervision packs, and road `tunnel`/`bridge` flags):

```sh
python scripts/build_sz_cs_supervision_and_verify_packs.py
```

To score the sealed predictions directly, run Stage 2. It checks the per-fold access audit and prediction hashes, then computes group metrics, tie-averaged AURC, decoder and branch comparisons, and paired spatial bootstrap intervals in `outputs/local-replay/`. Use `--stage1-dir` to score a different sealed replay and `--ckpt-dir` for its matching weights.

```sh
python -B -X utf8 scripts/run_pace_zone_stage2.py --output-dir outputs/local-replay
```

To replay Stage 1 deterministically from the 72 checked-in `.ubj` boosters (`--mode reload`, default, about 100 seconds across all 8 folds, with `0` site differences, `0.0` confidence drift, and `0` reads of `source_supervision/*.npz`), or to retrain all 72 boosters from scratch (`--mode retrain`, fixed `nthread=8`, about 35 minutes), point `--stage1-out` (and `--ckpt-dir` for retraining) at fresh directories. Retraining into the default `checkpoints/pace_zone` requires the explicit `--overwrite-checkpoints` flag.

```sh
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode reload --stage1-out outputs/my-pace-run/stage1_blind
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode retrain --ckpt-dir outputs/my-pace-run/ckpt --stage1-out outputs/my-pace-run/stage1_retrain
```

**Deterministic checkpoint parity.** The **86.28%** headline score comes from `outputs/pace_zone_final_20261203/`. Replaying it with `--mode reload` from `checkpoints/pace_zone/` reproduces all 5,978 rows bit-for-bit (`0` prediction differences and `0.0` max confidence difference). An independent `--mode retrain` in a separate process with a different `PYTHONHASHSEED` reproduces all 72 `.ubj` files with identical SHA-256 hashes (`checkpoints/pace_zone/manifest.json`).

**Baseline provenance.** `B0`–`B3` (`scripts/run_stage1_blind.py`) were re-run on the synchronized source supervision, and `B2_BarrierLabelProp` now uses real road/water barrier distances. `SASetTree`, `Fair_XGBoost`, and `GBeST` are archived predictions sealed before the Shenzhen label repair of 2026-12-02. They are marked `[Gen1-OldSup]` in the report. [Set-TabM report](outputs/verification/评测报告.md) · [SA-SetTree report](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md)

## Where to make changes

| If you are working on… | Start here |
| --- | --- |
| Policy constraints and geographic evidence | [Policy clause parser](src/multisource_zoning/policy_clause_parser.py), [Policy road resolver](src/multisource_zoning/policy_road_resolver.py), [Geo-network corridor index](src/multisource_zoning/geo_network_zoning.py), [Spatial barrier](src/multisource_zoning/spatial_barrier.py), [Policy compiler](src/multisource_zoning/compiler.py), [CNF solver](src/multisource_zoning/policy_cnf.py), [PACE-Zone features and scorer](src/multisource_zoning/pace_zone.py) |
| School-set predictions and evaluation | [Decoder](src/multisource_zoning/decoder.py), [Decoder constraints](src/multisource_zoning/decoder_constraints.py), [Posterior and confidence](src/multisource_zoning/decoder_posterior.py), [Evaluator](src/multisource_zoning/evaluator.py), [Stage 1](scripts/run_pace_zone_stage1.py), [Stage 2](scripts/run_pace_zone_stage2.py) |
| Housing, schools, or policies | [Data guide](data/DATA_MANIFEST.md), [CSV catalog](data/tabular_catalog/README.md), [evaluation labels](data/gold/tabular_labels/README.md) |
| Leakage guard, baselines and regression tests | [Audit guard](src/multisource_zoning/audit_guard.py), [Baselines](src/multisource_zoning/baselines.py), [Experiment scripts](scripts/), [tests](tests/) |

The optional MGeo comparison uses a separate pretrained checkpoint of about 2.34 GB. Install `.[mgeo,experiments]` and run `python scripts/fetch_mgeo_paper.py` to download it from the upstream sources. The MGeo training script uses CUDA. [Experiment instructions](docs/MGeo长沙深圳对比实验任务书_审核版_20261203.md) · [Upstream MGeo](https://github.com/PhantomGrapes/MGeo)

## Working together

Clone the repository and create a branch with `git switch -c feature/policy-parser`. After editing, run `python -m pytest`, stage the files you changed, and commit. Collaborators with write access can run `git push -u origin HEAD` and open a pull request to `main`. Other contributors can fork the repository, clone their fork, and open a pull request from it.

Project code is available under the MIT license. The data notices describe the OpenStreetMap and public enrollment sources separately. [License and data notices](LICENSE) · [Citation](CITATION.cff)
