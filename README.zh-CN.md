# 多源学区挖掘

给定一个小区，**PACE-Zone vFinal** 根据公开招生政策、小区与学校的位置、道路和水系，预测对口学校名单。评测覆盖深圳（龙华、龙岗、光明、坪山）和长沙（天心、芙蓉、雨花、开福）。深圳四区各有独立候选名单，长沙四区共用同一份 251 校目录。每折留出一个区，用同城其余三个区训练和校准。

公开输入共 5,978 个点位，其中 5,909 个有对口学校真值，归入 **5,807 组**（深圳 2,045 组、长沙 3,762 组）。封存模型的组均 Jaccard 为 **86.21%**，Jaccard AURC 为 **5.12%**。每组先算学校名单完全正确的点位比例，再按组平均，得到 **82.38%**。整组所有点位都判对的有 **4,780 组，占 82.31%**。所有预测均非空，且满足已编码的硬约束。

论文复现包包含 72 份权重、编译好的输入、封存预测和评分代码。复核记录给出了压缩包的 SHA-256，以及解压后重跑八个区的结果。[下载两城复现包（297 MiB）](https://github.com/1489214241/multi-source-school-district-mining/releases/download/pace-zone-vfinal-sz-cs-5807/PACE-Zone_SZ-CS_5807.zip) · [独立复核记录](outputs/submission_sz_cs/reproduction_check.json)

## 在自己的电脑上开始

安装 Git 和 Miniforge（或 Anaconda）后，在已启用 Conda 的 PowerShell 中运行以下命令。Conda 会安装 Python 3.12 和编译好的 `pycosat` 求解器。`pip install -e ".[dev]"` 会安装主方法所需的 PyTorch 和 XGBoost。运行 LightGBM 和 CatBoost 对照时使用 `".[dev,experiments]"`。

```powershell
git clone https://github.com/1489214241/multi-source-school-district-mining.git
cd multi-source-school-district-mining
conda create --yes -n school-zoning --override-channels -c conda-forge python=3.12 pycosat pip
conda activate school-zoning
python -m pip install -e ".[dev]"
python -m pytest
python -X utf8 scripts/inspect_real_case.py --district 龙华区 --name 尚峻御园
```

### 复核与复现

```powershell
# 0) Stage-0 数据契约核验：5,807 组锁死分母、总表行数与 SHA-256、8 区源监督包、深圳路网 tunnel/bridge 字段
python scripts/build_sz_cs_supervision_and_verify_packs.py

# 1) 直接对封存预测执行 Gate-A 零泄漏审计并重新精确计分（报告写入 outputs/local-replay/）
python -B -X utf8 scripts/run_pace_zone_stage2.py --output-dir outputs/local-replay

# 2) 从 72 份 .ubj 确定性重载 Stage-1（约 100 秒，0 次读取 source_supervision/*.npz）
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode reload --stage1-out outputs/my-pace-run/stage1_blind

# 3) （可选）从零重训 72 份 .ubj（约 35 分钟，固定 nthread=8）；写入默认 checkpoints/pace_zone 需显式加 --overwrite-checkpoints
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode retrain --ckpt-dir outputs/my-pace-run/ckpt --stage1-out outputs/my-pace-run/stage1_retrain
```

**确定性与零误差复现**：`86.21%` Jaccard 对应 `outputs/pace_zone_final_20261203/` 的封存预测。用 `checkpoints/pace_zone/` 中 `72` 份 `nthread=8` `.ubj` 执行 `--mode reload`，全部 `5,978` 行逐行零差异、置信度最大浮点误差 `0.0`。另起进程、换用不同 `PYTHONHASHSEED` 重训，`72/72` 份 `.ubj` 的 SHA-256 与 `checkpoints/pace_zone/manifest.json` 完全一致。[封存预测](outputs/pace_zone_final_20261203/stage1_blind/) · [72 份确定性权重](checkpoints/pace_zone/) · [评测报告](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)

两人协作时，有写权限的成员在本地新建分支（例如 `git switch -c feature/policy-parser`），修改并提交后运行 `git push -u origin HEAD`，再在 GitHub 上向 `main` 发起 Pull Request。使用个人 Fork 的成员可以从自己的仓库分支向本仓库发起 Pull Request。[英文安装与训练说明](README.md)

从一个真实小区看懂整个流程，可以打开[交互式小区案例流程图](docs/references_and_notes/visualizations/zoning-workflow.html)。

---

## 定型主框架：`PACE-Zone` vFinal

[两城三模块方法图](docs/figures/fig1_pace_zone_sz_cs_zh.pdf) · [英文方法图](docs/figures/fig1_pace_zone_sz_cs_en.pdf)

*Policy-Anchored Competition and Expected-Jaccard Decoding*，核心源码 [pace_zone.py](src/multisource_zoning/pace_zone.py)。方法说明见 [方法定稿说明](docs/方法定稿说明.md) 与 [CCF-A 方法包装蓝本](docs/CCF_A_模块化方法包装与实验蓝本_20261201.md)。

- **模块 ① 公开政策编译与锚点场**：通用条款解析器 [policy_clause_parser.py](src/multisource_zoning/policy_clause_parser.py) 与 [policy_road_resolver.py](src/multisource_zoning/policy_road_resolver.py) 处理括号排除、四至道路、多片区"或"子句与公开共片对。两者都不硬编码任何江河或省份名，水系只按通用后缀和几何跨度识别。由此编译出硬可行边界 `(I_q, E_q, Cl_q)` 与软 Kleene-CNF 一致性势函数（`+0.24 · sat_ok`），以及固定 `(1.0, 0.0)` 的双层公开锚点池和阻隔可达性门控 `psi_q = 1 - exp(-(m_reach / tau_0)^1.35)`。
- **模块 ② 同场竞争与同步遮蔽树打分**：`comp8` 留一竞争算子、`geo_prior24` 政策地理先验、`geotopo14` 局部路网拓扑，配合 `100%` 同步的 `30%` 学校级遮蔽，训练 `SyncRef`、`SyncRef+Geo`、`AnchorFree+Geo` 三分支 × 3 种子 `XGBoost`（`AnchorFree+Geo` 分支清零全部锚点列）。`tau_0`、`beta_geo` 在 3 个源区上校准，网格为 `TAU0_REACH_GRID = (0.07, 0.11, 0.16)` 和 `BETA_GEO_GRID = (0, 0.25, 0.5, 0.75)`。门控为纯查询级（`tau_s = 0`）。
- **模块 ③ 硬通道期望 Jaccard 集合解码**：锁定 `hard` 政策通道，叠加 `1850 m` 稀疏远端截断、集合级近邻共现投票，以及零声明 `AutoRegime` 经验贝叶斯体制收缩；源区自由样本多校率较低（`pi_src_free_multi < 0.02`）时离散菜单收敛到边际家族。输出贝叶斯期望 Jaccard 置信度 `c_hat_q`：长沙闭合规则（`complete_proved`）取 `1.0`；深圳开放保底规则（`superset_open`）不改预测集合，置信度改为后验期望 Jaccard。

### 定型盲测成绩（Gate-A `PASSED`，8/8 折，`0` 次已编码硬约束违例、`0` 空集）

| 切片 | 组数 | Jaccard | 组均 Exact（整组全对数） | Set-F1 | J-AURC / Ex-AURC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 两城合并 | 5,807 | **86.21%** | **82.38%（4,780）** | 87.38% | **5.12% / 6.21%** |
| 政策未知难例 | 3,252 | 80.36% | 76.39%（2,481） | 81.63% | 7.25% / 9.10% |
| 政策已知 | 2,555 | 93.66% | 90.01%（2,299） | 94.70% | 3.59% / 4.15% |
| 低密度稀疏 | 432 | 74.61% | 66.20%（286） | 77.65% | 11.81% / 17.76% |
| 深圳 | 2,045 | 81.48% | 70.81%（1,448） | 84.74% | 7.57% / 13.26% |
| 长沙 | 3,762 | 88.78% | 88.67%（3,332） | 88.81% | 4.29% / 4.40% |

两城等权的宏平均 Jaccard 为 `85.13%`。主模型相对 Set-TabM 的组均 Jaccard 高 `0.94` 个百分点（`p=0.0014`），相对使用旧版深圳监督的归档树模型 SASetTree 高 `0.47` 个百分点（95% 区间 `[-0.03, +0.99]`，`p=0.0668`）。[评测报告](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md) · [封存账本](outputs/pace_zone_final_20261203/verification/pace_zone_final_ledger.json)

### 固定打分权重的解码与分支对照（5,807 组，10,000 次 1 km 空间分块配对 Bootstrap）

| 对比配置 | Jaccard 差值 [95% 区间] 或置信度风险 | 双侧 `p` |
| :--- | :---: | :---: |
| 完整模型与关闭近邻投票、社区先验并重校准菜单的配置 | `+1.88 pp` `[+1.29, +2.52]` | `<0.0001` |
| 同用边际解码，启用与关闭政策约束（`Abl_MarginalDecoder` 对 `Abl_NoPolicyRules`） | `+0.65 pp` `[+0.15, +1.18]` | `0.0100` |
| 完整模型与无政策约束的边际解码（同时更换解码方式） | `+1.10 pp` `[+0.45, +1.77]` | `0.0014` |
| 三分支融合与只用无锚分支（`Abl_NoSyncRef`） | `+0.66 pp` `[+0.03, +1.31]` | `0.0406` |
| 期望 Jaccard 解码换成边际阈值（`Abl_MarginalDecoder`） | `+0.45 pp` `[+0.01, +0.87]`（全对率 `+1.46 pp` `[+0.75, +2.17]`） | `0.0456` |
| 开放规则把握度取 1.0（`OpenRuleHard1`）vs 期望 Jaccard 把握度 | J-AURC `6.91% → 5.12%`，Ex-AURC `10.25% → 6.21%` | — |

> 说明：代码保留了可选的候选校锚点因子参数 `tau_s`，但在深长两城八折源区校准中 `8/8` 折均取 `tau_s = 0.0`（与纯查询级门控 `PACEZone_XGB_QueryPsi` 逐行一致、增益 `0.00 pp`），故主文仅采用简洁查询级门控 `psi_q`，不将 `psi_{q,s}` 列为贡献点。

## 目录结构

```text
multisource-zoning/
├── README.md / README.zh-CN.md        # 项目总览与运行指南
├── pyproject.toml                     # Python 包配置与 CLI 入口（msz-inspect / msz-demo / msz-stage1 / msz-stage2）
├── src/multisource_zoning/
│   ├── audit_guard.py                 # Stage-1 严格输入白名单 + 按折监督隔离（拦截 data/gold、outputs 历史备份、目标区 .npz）
│   ├── registry.json                  # 两城八区纯政策基准注册表（2,045g + 3,762g）
│   ├── policy_clause_parser.py        # 模块 ①：通用条款解析（排除子句、四至、多片区 OR、公开共片对）
│   ├── policy_road_resolver.py        # 模块 ①：四至道路解析与围合多边形编译（通用水系后缀，无江河/省名硬编码）
│   ├── spatial_barrier.py             # 模块 ①：道路/水系阻隔穿越几何（地下隧道过滤、真实桥点）
│   ├── policy_cnf.py / compiler.py    # 模块 ①：CNF 可满足性与政策空间证据编译
│   ├── pace_zone.py                   # 模块 ②：PACE-Zone 特征、同步遮蔽 3 分支 XGBoost 与 .ubj 持久化
│   ├── decoder*.py                    # 模块 ③：约束期望 Jaccard 集合解码与置信度
│   ├── baselines.py                   # B0..B3（B2 接入真实阻隔距离）
│   ├── evaluator.py                   # Gate-A 审计、精确有理数评测、同置信度桶精确 AURC、配对空间 Bootstrap
│   └── set_tabm.py / custom_set_tree.py  # 历史对照基线
├── scripts/
│   ├── build_sz_cs_supervision_and_verify_packs.py  # Stage-0 数据契约核验/重建
│   ├── run_pace_zone_stage1.py        # PACE-Zone Stage-1 八折盲态入口（--mode reload / retrain）
│   ├── run_pace_zone_stage2.py        # PACE-Zone Stage-2 Gate-A 审计、消融与外部基线评测
│   └── run_stage1_blind.py            # Set-TabM 与 B0..B3 基线 Stage-1
├── tests/                             # pytest 单元与防泄漏契约测试
├── data/                              # 深长两城数据（详见 data/DATA_MANIFEST.md）；gold/ 仅 Stage-2 可读
├── checkpoints/                       # pace_zone/ 72 份 .ubj；shenzhen/、changsha/ 24 份历史 Set-TabM 权重
├── outputs/                           # Stage-1 封存预测与 Stage-2 评测报告
└── docs/                              # 方法说明、证据台账与框架图
```

## 历史对照

早期 `Set-TabM` 主方法与 `SA-SetTree` 扩展研究目录下的归档报告基于更早期的样本口径封存，仅在各自归档报告内对照；深长两城 `5,807` 组统一同台复算成绩请直接查阅 [PACE_Zone定型版评测报告.md](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)。[Set-TabM 历史报告](outputs/verification/评测报告.md) · [SA-SetTree 历史报告](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md) · [参照距离历史对照](outputs/reference_distance_xgb/verification/参照距离对照报告.md)
