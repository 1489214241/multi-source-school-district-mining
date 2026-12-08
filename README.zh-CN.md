# 多源学区挖掘

给定一个小区，**PACE-Zone v9（纯单树三模块版）** 根据公开招生政策、小区与学校的位置、道路和水系，预测对口学校名单。评测覆盖深圳（龙华、龙岗、光明、坪山）和长沙（天心、芙蓉、雨花、开福），并支持杭州四区（拱墅、萧山、富阳、临安）独立扩展评测。深圳四区各有独立候选名单，长沙四区共用同一份 251 校目录。同城留一区设定下所属城市事先已知，每折留出一个区，用同城其余三个区训练和校准。

公开输入共 5,978 个点位，其中 5,909 个有对口学校真值，归入 **5,807 组**（深圳 2,045 组、长沙 3,762 组）。封存定型纯单树模型（已完成跨区同楼盘源端净化）的组均 Jaccard 为 **86.71%**，Jaccard AURC 为 **3.80%**。每组先算学校名单完全正确的点位比例，再按组平均，得到 **82.81%**。整组所有点位都判对的有 **4,805 组，占 82.75%**（杭州四区 `3,561` 组独立扩展评测组均 Jaccard 为 **87.20%**、整组全对 **2,986** 组、J-AURC **4.24%**，三城十二区合计 `9,368` 组达 **86.90%**、整组全对 **7,791** 组）。所有预测均非空，且满足已编码的硬约束。

仓库内置定型版 **深长 24 份 + 杭州 12 份 `.ubj` 纯单树权重**（`checkpoints/pace_zone/` 与 `checkpoints/pace_zone_hangzhou/`，均为 1 分支 `sync_geo` × 3 种子，零 `af_geo`、零 `sync_ref`、零 `tau_0`/`beta_geo` 门控）、三城编译好的输入、封存预测和评分代码；早期三分支 v7 版（72 份 `.ubj`）的独立归档压缩包与 SHA-256 复核记录亦保留供溯源核查。[深长 Gate-A 审计](outputs/pace_zone_final_20261203/verification/gate_a_pace_zone_audit.json) · [杭州评测账本](outputs/pace_zone_hangzhou_final/verification/pace_zone_hangzhou_ledger.json) · [下载 v7 归档复现包](https://github.com/1489214241/multi-source-school-district-mining/releases/download/pace-zone-v7-sz-cs-5807/PACE-Zone_SZ-CS_5807.zip) · [v7 独立复核记录](outputs/submission_sz_cs/reproduction_check.json)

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

# 2) 从 24 份 .ubj 纯单树权重确定性重载 Stage-1（约 80 秒，0 次读取 source_supervision/*.npz）
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode reload --stage1-out outputs/my-pace-run/stage1_blind

# 3) （可选）从零重训深长 24 份 .ubj 纯单树权重（固定 nthread=8）；写入默认 checkpoints/pace_zone 需显式加 --overwrite-checkpoints
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode retrain --ckpt-dir outputs/my-pace-run/ckpt --stage1-out outputs/my-pace-run/stage1_retrain

# 4) （可选）直接重载杭州 12 份 .ubj 纯单树权重并复核 3,561 组评测结果
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode reload --include-hangzhou --views hangzhou_pure_policy --ckpt-dir checkpoints/pace_zone_hangzhou --stage1-out outputs/my-hz-run/stage1_blind
python -B -X utf8 scripts/run_pace_zone_stage2.py --stage1-dir outputs/my-hz-run/stage1_blind --ckpt-dir checkpoints/pace_zone_hangzhou --output-dir outputs/my-hz-run/verification
```

**重跑核验。** 加载仓库内发布的 24 个纯单树模型文件（`--mode reload`）后，在全部 5,978 个点位给出的学校名单和置信度，均与从零重新训练（`--mode retrain`）得到的结果逐位完全一致。[封存预测](outputs/pace_zone_final_20261203/stage1_blind/) · [Gate-A 审计记录](outputs/pace_zone_final_20261203/verification/gate_a_pace_zone_audit.json)

两人协作时，有写权限的成员在本地新建分支（例如 `git switch -c feature/policy-parser`），修改并提交后运行 `git push -u origin HEAD`，再在 GitHub 上向 `main` 发起 Pull Request。使用个人 Fork 的成员可以从自己的仓库分支向本仓库发起 Pull Request。[英文安装与训练说明](README.md)

从一个真实小区看懂整个流程，可以打开[交互式小区案例流程图](docs/references_and_notes/visualizations/zoning-workflow.html)。

---

## 定型主框架：`PACE-Zone` v9（纯单树三模块）

*Policy-Anchored Competition and Expected-Jaccard Decoding*，核心源码 [`pace_zone.py`](src/multisource_zoning/pace_zone.py)。方法说明见 [方法定稿说明](docs/方法定稿说明.md) 与 [CCF-A 方法包装蓝本](docs/CCF_A_模块化方法包装与实验蓝本_20261201.md)。

- **模块 ① 离散三值政策符号编译与硬可行域**：通用条款解析器 [`policy_clause_parser.py`](src/multisource_zoning/policy_clause_parser.py) 与 [`policy_road_resolver.py`](src/multisource_zoning/policy_road_resolver.py) 处理递归括号排除、行内 `除…外`、分期/分区/门牌号段点名、四至道路与公开共片对，完整融通白名单内 `policy.csv` 与原始公告 `raw/{district}/policy.json`；[`policy_cnf.py`](src/multisource_zoning/policy_cnf.py) 与 [`decoder_constraints.py`](src/multisource_zoning/decoder_constraints.py) 编译硬可行边界 `(I_q, E_q, Cl_q)` 与软 Kleene-CNF 指示 `sat_ok`，统一锁定 `(1.0, 0.0)` 硬公开锚点池。
- **模块 ② 连续政策四至几何场、三维路网阻隔与同步遮蔽单树打分**：[`geo_network_zoning.py`](src/multisource_zoning/geo_network_zoning.py) 与 [`spatial_barrier.py`](src/multisource_zoning/spatial_barrier.py) 构建同区统一桥隧三维阻隔走廊索引（零地名硬编码），与 `geo_prior24` 连续四至/方位/行政区几何场、`geotopo14` 单调约束局部路网拓扑和 `comp8` 等权单位长度留一竞争算子融合，配合全通道 `100%` 同步的 `30%` 学校级反事实遮蔽，仅训练单一 `sync_geo` 分支 × 3 种子 `XGBoost`（深长共 `24` 份 `.ubj`、杭州 `12` 份 `.ubj`，彻底移除 `af_geo` 无锚树、`sync_ref` 与 `tau_0`/`psi_q`/`beta_geo` 门控），在 3 个源区通过留一源区交叉验证（LOSO OOF）直接将无偏对数赔率交接给模块 ③。
- **模块 ③ 可学习结构化集合能量解码与开放规则风险证书**：锁定 `(1.0, 0.0)` 硬政策通道与 `1800 m` 物理远端锚点裁剪，在单一 `B = 10, K = 16` 结构化候选池上由 3 个源区通过 `L-BFGS-B` 连续学习 8 维集合能量权重，输出合法最优学校集合及全期望 Jaccard 置信度证书 `c_hat_q`。

### 定型盲测成绩（Gate-A `PASSED`，8/8 折，`24` 份纯单树 `.ubj`，`0` 次已编码硬约束违例、`0` 空集）

| 切片 | 组数 | Jaccard | 组均 Exact（整组全对数） | Set-F1 | J-AURC / Ex-AURC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 两城合并 | 5,807 | 86.71% | 82.81%（4,805） | 87.85% | 3.80% / 4.94% |
| 政策未知难例 | 3,252 | 80.75% | 76.68%（2,491） | 81.99% | 6.87% / 8.58% |
| 政策已知 | 2,555 | 94.30% | 90.60%（2,314） | 95.30% | 1.71% / 2.18% |
| 低密度稀疏 | 432 | 74.71% | 64.12%（277） | 78.31% | 11.44% / 18.30% |
| 深圳 | 2,045 | 83.47% | 72.67%（1,486） | 86.59% | 5.81% / 10.92% |
| 长沙 | 3,762 | 88.48% | 88.32%（3,319） | 88.53% | 2.92% / 2.94% |

两城等权的宏平均 Jaccard 为 `85.97%`。相对同单树打分权重的边际阈值解码（`Abl_MarginalDecoder`），模块 ③ 在多校联招普遍的深圳将组均 Jaccard 由 `81.48%` 提升至 **`83.47%`**（`+1.99` 个百分点），在单校划片为主的长沙稳中有升（`88.26% → 88.48%`，净增 `40` 个全对组），在杭州四区独立泛化评测（`3,561` 组）亦反超边际阈值达 **`87.20%`**（对 `87.09%`，未知难例 `83.70%` 对 `83.55%`、稀疏片区 `85.44%` 对 `85.38%`，显著高于关闭政策约束的 `83.13%` 达 `+4.07` 个百分点 `p=0.0002`，且将 J-AURC 由边际概率的 `6.41%` 降至 **`4.24%`**），并通过全期望风险证书将深长两城 J-AURC / Ex-AURC 由开放规则硬置 `1.0` 时的 `6.35% / 9.76%` 降至 **`3.80% / 4.94%`**。主模型相对 Set-TabM 的组均 Jaccard 高 `1.44` 个百分点（`p=0.0006`），相对归档 `SASetTree` 高 `0.97` 个百分点（`p=0.0048`），将同一可学习解码器直接接入外部 `MGeo` 分数（`MGeo_Plus_Mod3`）使两城 Jaccard 由 `75.07%` 升至 **`82.58%`**（`+7.51` 个百分点，`p=0.0002`）。[评测报告](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md) · [封存账本](outputs/pace_zone_final_20261203/verification/pace_zone_final_ledger.json)

### 固定单树打分权重的解码与约束对照（5,807 组，10,000 次 1 km 空间分块配对 Bootstrap）

| 对比配置 | Jaccard 差值 [95% 区间] 或置信度风险 | 双侧 `p` |
| :--- | :---: | :---: |
| 完整模型与移除局部近邻参考证据并重学权重的配置（`Abl_NoNeighborVote`） | `+2.46 pp` `[+1.76, +3.21]`（组均 Exact 差值 `+4.05 pp`） | `0.0002` |
| 同用边际解码，启用与关闭政策约束（`Abl_MarginalDecoder` 对 `Abl_NoPolicyRules`） | `+0.90 pp` `[+0.48, +1.36]`（组均 Exact 差值 `+2.18 pp`） | `0.0002` |
| 完整模型与无政策约束的边际解码（`Abl_NoPolicyRules`，同时更换解码方式） | `+1.74 pp` `[+1.09, +2.42]`（组均 Exact 差值 `+4.79 pp`） | `0.0002` |
| 可学习结构化集合解码换成边际阈值（`Abl_MarginalDecoder`） | `+0.84 pp` `[+0.29, +1.40]`（组均 Exact 差值 `+2.61 pp`） | `0.0032` |
| 开放规则把握度取 1.0（`OpenRuleHard1`）vs 期望 Jaccard 把握度 | J-AURC `6.35% → 3.80%`，Ex-AURC `9.76% → 4.94%` | — |

## 目录结构

```text
multisource-zoning/
├── README.md / README.zh-CN.md        # 项目总览与运行指南
├── pyproject.toml                     # Python 包配置与 CLI 入口（msz-inspect / msz-demo / msz-stage1 / msz-stage2）
├── src/multisource_zoning/
│   ├── audit_guard.py                 # Stage-1 严格输入白名单 + 按折监督隔离（拦截 data/gold、outputs 历史备份、目标区 .npz）
│   ├── registry.json                  # 两城八区纯政策基准注册表（2,045g + 3,762g）
│   ├── policy_clause_parser.py        # 模块 ①：通用条款解析（递归括号排除、四至、双轴有界多片区 OR、公开共片对）
│   ├── policy_road_resolver.py        # 模块 ①：统一测绘常量、四至道路消歧与围合多边形编译（零地名硬编码）
│   ├── geo_network_zoning.py          # 模块 ①/②：统一桥隧三维阻隔走廊索引（FastPurifiedCorridorIndex）与 geotopo14
│   ├── spatial_barrier.py             # 模块 ①：原子跨河交点、三级街廓围合分配与政策分隔提取基础工具
│   ├── policy_cnf.py / compiler.py    # 模块 ①：必要/非粗粒度充分 Kleene-CNF 可满足性与政策空间编译
│   ├── pace_zone.py                   # 模块 ②：PACE-Zone 特征、30% 同步遮蔽单树 XGBoost 与 .ubj 持久化
│   ├── decoder*.py                    # 模块 ③：软硬排他分层、L-BFGS-B 可学习集合能量解码与校准置信度
│   ├── baselines.py                   # B0..B3（B2 接入真实阻隔距离）
│   ├── evaluator.py                   # Gate-A 审计、精确有理数评测、同置信度桶精确 AURC、配对空间 Bootstrap
│   └── set_tabm.py / custom_set_tree.py  # 历史对照基线
├── scripts/
│   ├── build_sz_cs_supervision_and_verify_packs.py  # Stage-0 数据契约核验/重建
│   ├── run_pace_zone_stage1.py        # PACE-Zone Stage-1 八折盲态入口（--mode reload / retrain）
│   ├── run_pace_zone_stage2.py        # PACE-Zone Stage-2 Gate-A 审计、消融与外部基线评测
│   └── run_stage1_blind.py            # Set-TabM 与 B0..B3 基线 Stage-1
├── tests/                             # pytest 单元与防泄漏契约测试
├── data/                              # 深、长、杭三城数据（详见 data/DATA_MANIFEST.md）；gold/ 仅 Stage-2 可读
├── checkpoints/                       # pace_zone/ 深长 24 份 + pace_zone_hangzhou/ 杭州 12 份纯单树 .ubj；shenzhen/、changsha/ 24 份历史 Set-TabM 权重
├── outputs/                           # Stage-1 封存预测与 Stage-2 评测报告
└── docs/                              # 方法说明、证据台账与框架图
```

## 历史对照

早期 `Set-TabM` 主方法与 `SA-SetTree` 扩展研究目录下的归档报告基于更早期的样本口径封存，仅在各自归档报告内对照；深长两城 `5,807` 组统一同台复算成绩请直接查阅 [`PACE_Zone定型版评测报告.md`](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)。[Set-TabM 历史报告](outputs/verification/评测报告.md) · [SA-SetTree 历史报告](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md) · [参照距离历史对照](outputs/reference_distance_xgb/verification/参照距离对照报告.md)
