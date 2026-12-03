# 多源学区挖掘

给定一个小区和本区的候选小学，项目结合公开招生政策、小区与学校的位置、道路和水系，预测这个小区可以就读的学校集合。当前主方法是 **PACE-Zone**。在深圳、长沙、杭州各留出一个区作预测，用同城其余三个区训练，轮换覆盖 12 个区。当前评测有 **8,472 个核验小区组**。下文也保留了早期 Set-TabM 在 7,559 组上的实验记录。

## 在自己的电脑上开始

安装 Git 和 Miniforge（或 Anaconda）后，在已启用 Conda 的 PowerShell 中运行以下命令。Conda 会安装 Python 3.12 和编译好的 `pycosat` 求解器。可编辑安装会直接使用本地源码，修改代码后可立即重跑测试。

```powershell
git clone https://github.com/1489214241/multi-source-school-district-mining.git
cd multi-source-school-district-mining
conda create --yes -n school-zoning --override-channels -c conda-forge python=3.12 pycosat pip
conda activate school-zoning
python -m pip install -e ".[dev,experiments]"
python -m pytest
python -X utf8 scripts/inspect_real_case.py --district 龙华区 --name 尚峻御园
```

复核当前主结果时，运行下列命令。它读取随仓库提供的封存预测，重新检查哈希并计分，报告写入 `outputs/local-replay/`。

```powershell
python -B -X utf8 scripts/run_pace_zone_stage2.py --output-dir outputs/local-replay
```

85.34% Jaccard 对应 `pace_zone_final_20261203` 的封存预测。仓库当前训练脚本的 SHA-256 对应后来用于 MGeo 对照的一版 PACE 运行。两次覆盖同样的 9,637 个点，主模型在 129 个点上选出的学校集合有差异（深圳 58、长沙 14、杭州 57）。两版预测均可按 `district + site_id` 对照。[主报告对应的预测](outputs/pace_zone_final_20261203/stage1_blind/) · [当前脚本对应的参照预测](outputs/mgeo_calibrated_20261203/pace_reference/stage1_blind/)

两人协作时，有写权限的成员在本地新建分支（例如 `git switch -c feature/policy-parser`），修改并提交后运行 `git push -u origin HEAD`，再在 GitHub 上向 `main` 发起 Pull Request。使用个人 Fork 的成员可以从自己的仓库分支向本仓库发起 Pull Request。[英文安装与训练说明](README.md)

---

从一个真实小区看懂整个流程，可以打开[交互式小区案例流程图](docs/references_and_notes/visualizations/zoning-workflow.html)。在本地用浏览器打开后，点选任一步即可对照条款、预测和官方归属，也可以写下针对这一步的建议。

## 最新定型主框架：`PACE-Zone`（精简无冗余三模块架构）

经三城十二区全量 **`8,472` 个官方核验小区组**（深圳 `2,045` 组 + 长沙 `3,762` 组 + 杭州扩展核验后 `2,665` 组，含 `5,160` 组纯未知难例与 `1,390` 组低密度盲区）上的 11 臂零泄漏单因素冗余性消融检验（详见 [三模块组件冗余性单因素盲测核验报告](docs/三模块组件冗余性单因素盲测核验报告_20261202.md) 与 [CCF-A 方法包装蓝本](docs/CCF_A_模块化方法包装与实验蓝本_20261201.md)），项目主推架构已收敛定型为 **`PACE-Zone`**（*Policy-Anchored Competition and Expected-Jaccard Decoding*，核心源码 [src/multisource_zoning/pace_zone.py](src/multisource_zoning/pace_zone.py)）：

- **精简去冗**：剔除模块 ③ 中冗余的 `G2` 软参照池 6 组权重网格搜索（统一固定使用 `G1 (1.0, 0.0)` 高置信硬锚点池，解码校准提速 6 倍），剔除 `Set-TabM` 事后融合分支，保留源区自适应 2-hop 同街区平滑（`enable_block_diffusion=True`，并附无扩散对照 `PACEZone_XGB_NoDiff`）。
- **核心保留**：模块 ① 符号政策可行域（`PolicyCNF`）与提纯走廊阻隔可达性门控 `psi_q` → 模块 ② `comp8` 留一同场竞争算子 + 30% 学校级同步遮蔽 3 种子自适应 `XGBoost`（密集双分支 + 稀疏无锚点 `AnchorFree+Geo`）→ 模块 ③ `1850 m` 稀疏远端截断 + 集合级近邻共现投票 + 零声明 `AutoRegime` 期望 Jaccard 解码。
- **定型盲测成绩（Gate-A 零泄漏审计通过，`0` 政策违例、`0` 空集预测）**：
  - **三城全量 `8,472` 组**：**`85.34%` Jaccard / `81.79%` 集合全对率（`6,924` 组全对，较精简前净增 `+25` 组，`+108W / -67L`，`AURC = 6.16%`）**（关闭扩散 `PACEZone_XGB_NoDiff` 亦达 `85.32%` / `6,927` 组）；
  - **纯未知难例 `5,160` 组 / 低密度盲区 `1,390` 组**：**`79.66%`（`+0.27 pp`） / `74.87%`（`+0.46 pp`）Jaccard**；
  - **深长合并 `5,807` 组**：**`86.29%` Jaccard / `82.39%` 集合全对率（`4,779` 组全对，较精简前统计显著 `+0.39 pp`，`95% CI [+0.10, +0.69]`）**。
- **使用新目录重新训练和评测**（PowerShell，已安装上述依赖）：
  ```powershell
  $env:PACE_ZONE_STUDY_DIR = Join-Path $PWD 'outputs/my-pace-run'
  python -B -X utf8 -u scripts/run_pace_zone_stage1.py
  python -B -X utf8 -u scripts/run_pace_zone_stage2.py
  Remove-Item Env:PACE_ZONE_STUDY_DIR
  ```
  封存账本与分行政区明细见 [pace_zone_final_ledger.json](outputs/pace_zone_final_20261203/verification/pace_zone_final_ledger.json) 与 [PACE_Zone定型版评测报告.md](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)。

## 历史扩展研究对照（`SA-SetTree` 与参照阻隔距离对照）

下一版论文采用 **SA-SetTree** 给候选学校打分，以 **XGBoost** 作强基线。二者共用政策与空间证据以及集合选校流程。在同城留一区的 7,559 个小区组上，二者的 Jaccard 分别为 84.07% 和 83.94%，配对差值为 +0.13 个百分点，95% 空间分块区间为 [−0.34, +0.60]。本仓库原定版的 Set-TabM 权重、运行方式及结果见下文。[树模型盲态预测脚本](scripts/run_custom_tree_stage1_blind.py) · [同口径比较与区间](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md)

参照距离的单因素对照使用相同的 XGBoost 分数、政策参照小区和选校规则，分别按直线距离和带道路、水系、铁路穿越惩罚的距离检索参照。加入阻隔后，19 组从判错变为全对，17 组从全对变为判错，三城 Jaccard 差为 +0.0048 个百分点。[对照报告与全部变动小区](outputs/reference_distance_xgb/verification/参照距离对照报告.md)

按顺序运行 `python -B scripts/run_reference_distance_stage1.py` 和 `python scripts/run_reference_distance_stage2.py`。已封存的预测可直接运行第二条命令复核。重新预测时可给第一步传入新的 `--output` 目录，再将该目录作为第二步的 `--stage1`，并为评分指定独立的 `--output`。

## 一、目录结构

```text
multisource-zoning/
├── README.md                          # 项目总览、主实验与扩展实验成绩、跨平台运行指南
├── LICENSE                            # 代码 MIT 许可与 OSM / 政府公开政策数据归属声明
├── CITATION.cff                       # 标准学术引用元数据
├── .gitignore                         # Python 构建产物、缓存与临时目录忽略规则
├── pyproject.toml                     # 标准 Python 包配置与跨平台 CLI 入口（multisource-zoning）
├── src/
│   └── multisource_zoning/            # 定版三模块核心包与同协议评测套件
│       ├── __init__.py
│       ├── audit_guard.py             # Stage-1 零泄漏运行时审计钩子（物理拦截 data/gold 与目标区监督）
│       ├── registry.json              # 三城十二区纯政策全量基准配置注册表
│       ├── policy_cnf.py              # 多条款政策公式精确 CNF 可满足性求解器
│       ├── schemas.py                 # 统一中间表示（DistrictEvidenceIR / FeasibleSpace / SetDecisionResult）
│       ├── compiler.py                # 模块 ①：政策空间证据编译器（面向新城市/新区扩展）
│       ├── v13_data.py                # 模块 ①：三城十二区标准编译包、留一区源监督与 Stage-1 公共工具
│       ├── set_tabm.py                # 模块 ②：统一 Set-TabM 候选集竞争深度打分网络与持久化封装
│       ├── decoder_constraints.py     # 模块 ③ 子模块：符号可行性核验、经验贝叶斯体制先验与近邻池提取
│       ├── decoder_candidates.py      # 模块 ③ 子模块：可行候选集菜单构造与零单校社区路由
│       ├── decoder_posterior.py       # 模块 ③ 子模块：约束期望 Jaccard 后验计算与目标集解码
│       ├── decoder_core.py            # 模块 ③：向后兼容内核导出门面
│       ├── decoder.py                 # 模块 ③：源区自适应集合解码器（零声明 AutoRegime / KnownRegime / CNF 约束）
│       ├── baselines.py               # 同协议对比基线与解码消融（B0..B3 / Abl_MarginalDecoder）
│       ├── pace_zone.py               # 最新定型主框架 PACE-Zone（无 G2 6 网格搜索、纯树竞争耦合与 G1 期望 Jaccard 解码）
│       ├── custom_set_tree.py         # 扩展研究：自研两阶段空间竞技场耦合集合树（SA-SetTree，可选依赖）
│       ├── pipeline.py                # 面向自定义数据的三模块端到端管线（支持权重与校准参数 save/load）
│       ├── cli.py                     # 跨平台命令行入口（msz-inspect / msz-demo / msz-stage1 / msz-stage2）
│       └── evaluator.py               # Stage-2 独立门禁审计（Gate-A）与 7,559 组精确有理数评测（Gate-B）
├── scripts/
│   ├── run_pace_zone_stage1.py        # 最新定型 PACE-Zone Stage-1 十二折盲态运行入口
│   ├── run_pace_zone_stage2.py        # 最新定型 PACE-Zone Stage-2 Gate-A 审计与 8,472 组评测入口
│   ├── inspect_real_case.py           # 真实小区只读溯源：公开政策、编译证据、封存预测与地图真值
│   ├── demo_synthetic_pipeline.py     # 最小合成数据端到端契约自检脚本
│   ├── run_stage1_blind.py            # 主实验 Stage-1 十二折盲态运行入口（--mode reload / --mode retrain）
│   ├── run_stage2_evaluate.py         # 主实验 Stage-2 独立门禁审计与 7,559 组全量精确评测入口
│   ├── run_custom_tree_stage1_blind.py# 扩展树研究 Stage-1 盲态运行入口（需安装 .[experiments]）
│   └── run_custom_tree_stage2_eval.py # 扩展树研究 Stage-2 门禁审计与 14 模型对照评测入口
├── tests/                             # pytest 自动化单元与防泄漏契约测试套件
├── data/                              # 三城十二区对称结构数据目录（详见 data/DATA_MANIFEST.md）
│   ├── DATA_MANIFEST.md               # 数据目录一页导览与样本量对账表
│   ├── tabular_catalog/               # 三城 12 区统一 CSV 公开标准总表（sites / schools / policy）
│   ├── shenzhen/                      # 深圳四区（龙华、龙岗、光明、坪山：2,035 组评测 / 2,076 行盲态预测）
│   ├── changsha/                      # 长沙四区（天心、芙蓉、雨花、开福：3,762 组 / 3,864 行评测；3,931 行盲态预测）
│   ├── hangzhou/                      # 杭州四区（拱墅、萧山、富阳、临安：1,762 组 / 1,776 栋楼评测；3,765 行盲态预测）
│   └── gold/                          # 官方真值（仅 Stage-2 读取，Stage-1 全程由 sys.addaudithook 硬拦截）
├── checkpoints/                       # 纯政策定版 Set-TabM 全部 36 份权重（12 折 × 3 种子，重载误差 0.0）
├── outputs/                           # Stage-1 盲态预测封存与 Stage-2 精确评测报告
└── docs/                              # 定版方法说明、协议对照证据台账（evidence_ledgers/）与框架图
```

---

## 二、历史 Set-TabM 实验成绩（三城十二区 `7,559` 组）

主评测协议完全不使用任何目标区核验抽样或外部平台补参照，仅以公开招生政策直接解析出的高置信锚点作为目标区空间参照，并在三城十二区全部 **`7,559` 个官方已标注小区组**（含 **`4,542` 组**政策无法直接判定的纯未知难例）上统一评测：

| 方法 / 消融 | 深圳 (2,035g) J% / Ex% | 长沙 (3,762g) J% / Ex% | 杭州 (1,762g) J% / Ex% | 三城宏平均 J% | 7,559g 全量 J% / Ex% | 4,542g 未知难例 J% | 7,559g ΔJ vs 主方法 (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SetTabM_AutoRegime`（主方法：零体制声明）** | **81.31 / 70.52** | **87.52 / 87.43** | 76.96 / 75.60 | **81.93** | **83.39 / 80.12** | **76.49%** | — (`AURC = 6.57%`) |
| `SetTabM_KnownRegime`（公开体制声明对照） | 80.61 / 69.68 | 87.52 / 87.43 | 77.60 / 75.65 | 81.91 | 83.35 / 79.91 | 76.43% | `+0.04` `[-0.25, +0.33]` |
| `Abl_G1_BaseRefOnly`（去掉分层参考池 `G2`） | 80.63 / 69.78 | 87.66 / 87.56 | 77.64 / 76.28 | 81.97 | 83.43 / 80.14 | 76.60% | `-0.04` `[-0.30, +0.20]`（深圳主方法显著 `+0.68` `[+0.08, +1.33]`） |
| `Abl_MarginalDecoder`（边际独立阈值解码消融） | 79.41 / 65.80 | 87.66 / 87.43 | **78.00** / 72.25 | 81.69 | 83.19 / 78.07 | 76.23% | `+0.20` `[-0.46, +0.89]`（全量 Ex% **`+2.05 pp`**；深圳显著 **`+1.91`** `[+0.79, +3.10]`） |
| `B3_HistGBDT`（同特征梯度提升树集成） | 78.17 / 62.65 | 87.09 / 86.99 | 76.27 / 67.34 | 80.51 | 82.17 / 75.86 | 74.53% | **`+1.22` `[+0.28, +2.19]`**（显著；全量 Ex% **`+4.26 pp`**） |
| `B0_PolicyOnly`（纯符号政策可行域基线） | 72.92 / 60.54 | 77.11 / 77.02 | 72.70 / 71.40 | 74.25 | 74.96 / 71.27 | 62.52% | **`+8.43` `[+6.96, +9.99]`**（显著；未知难例 **`+13.97 pp`**） |
| `B1_SpatialKNN`（政策参考池空间核投票） | 73.23 / 59.85 | 79.25 / 79.16 | 59.76 / 55.90 | 70.75 | 73.09 / 68.54 | 59.42% | **`+10.30` `[+8.55, +12.25]`**（显著） |
| `B2_BarrierLabelProp`（物理阻隔图标签传播） | 72.72 / 59.51 | 78.03 / 76.56 | 59.15 / 55.68 | 69.97 | 72.20 / 67.10 | 57.94% | **`+11.19` `[+9.37, +13.16]`**（显著） |

- **严格零泄漏审计（Gate-A）**：`passed = True`；全程保持 **`0` 政策违规、`0` 空集预测**，`36/36` 份 `.pt` 权重双次重载最大误差 `0.0`，Stage-1 期间 `0` 次访问 `data/gold/` 与任何外部真值文件。
- **扩展候选集提升树对照（`SA-SetTree`）**：在相同纯政策 `7,559g` 盲测基准与模块 ③ 解码器下，`src/multisource_zoning/custom_set_tree.py` 额外提供了满配树基线（`CatBoost` / `LightGBM` / `XGBoost` / `LambdaMART`）与两阶段空间竞技场耦合集合树 `SA-SetTree`（`84.07% / 80.51%`，神经+集合树等权融合 `84.15% / 80.88%`），详见 [魔改集合树实验报告_20261130.md](docs/evidence_ledgers/魔改集合树实验报告_20261130.md)。

---

## 三、早期 Set-TabM 工具与运行入口

本节保留原实验使用的工具和命令。7,559 组的数字来自历史封存报告，当前数据已扩充至 8,472 组；复核当前主表请使用上方的 PACE-Zone 命令。

### 1. 环境安装

```bash
# 标准安装核心框架与 CLI（Linux / macOS / Windows 通用）
pip install -e ".[dev]"

# （可选）安装扩展集合树对比研究所需的 LightGBM / XGBoost / CatBoost
pip install -e ".[dev,experiments]"
```

### 2. 单元测试与真实小区案例回看

默认展示深圳龙华区的“珑门”与“鸿荣源尚峻御园”，逐层对照公开条款、模块 ① 编译证据、Stage-1 封存预测与 Stage-2 官方真值（详见 [数据目录导览](data/DATA_MANIFEST.md)）：

**Linux / macOS (Bash)**：
```bash
pytest
msz-inspect
msz-inspect --district 龙华区 --name 尚峻御园
msz-demo
```

**Windows (PowerShell)**：
```powershell
pytest
python -B -X utf8 scripts/inspect_real_case.py
python -B -X utf8 scripts/inspect_real_case.py --district 龙华区 --name 尚峻御园
python -B -X utf8 scripts/demo_synthetic_pipeline.py
```

### 3. 主实验与扩展实验盲测复现

**Linux / macOS (Bash)**：
```bash
# 1) 从 36 份纯政策冠军权重执行 Stage-1 十二折盲态重载校准与基线预测
PYTHONDONTWRITEBYTECODE=1 python -B -X utf8 -u scripts/run_stage1_blind.py --mode reload

# 2) 执行 Stage-2 独立门禁审计（Gate-A）与 7,559 组全量精确评测（Gate-B）
PYTHONDONTWRITEBYTECODE=1 python -B -X utf8 -u scripts/run_stage2_evaluate.py

# 3) （可选）从零完整重训 12 折 × 3 种子纯政策 Set-TabM 模型
PYTHONDONTWRITEBYTECODE=1 python -B -X utf8 -u scripts/run_stage1_blind.py --mode retrain

# 4) （可选，需安装 .[experiments]）复现扩展集合树 SA-SetTree Stage-2 独立评测
PYTHONDONTWRITEBYTECODE=1 python -B -X utf8 -u scripts/run_custom_tree_stage2_eval.py
```

**Windows (PowerShell)**：
```powershell
$env:PYTHONDONTWRITEBYTECODE="1"
python -B -X utf8 -u scripts/run_stage1_blind.py --mode reload
python -B -X utf8 -u scripts/run_stage2_evaluate.py

# （可选）扩展集合树 SA-SetTree 独立门禁审计与评测
python -B -X utf8 -u scripts/run_custom_tree_stage2_eval.py
```
