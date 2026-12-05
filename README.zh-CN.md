# 多源学区挖掘

给定一个小区，**PACE-Zone vFinal** 根据公开招生政策、小区与学校的位置、道路和水系，预测对口学校名单。评测覆盖深圳（龙华、龙岗、光明、坪山）和长沙（天心、芙蓉、雨花、开福）。深圳四区各有独立候选名单，长沙四区共用同一份 251 校目录。每折留出一个区，用同城其余三个区训练和校准。

公开输入共 5,978 个点位，其中 5,909 个有对口学校真值，归入 **5,807 组**（深圳 2,045 组、长沙 3,762 组）。封存模型的组均 Jaccard 为 **86.28%**，Jaccard AURC 为 **4.20%**。每组先算学校名单完全正确的点位比例，再按组平均，得到 **82.12%**。整组所有点位都判对的有 **4,765 组，占 82.06%**。所有预测均非空，且满足已编码的硬约束。

论文复现包包含 72 份权重、编译好的输入、封存预测和评分代码。复核记录给出了压缩包的 SHA-256，以及解压后重跑八个区的结果。[下载两城复现包（296 MiB）](https://github.com/1489214241/multi-source-school-district-mining/releases/download/pace-zone-vfinal-sz-cs-5807/PACE-Zone_SZ-CS_5807.zip) · [独立复核记录](outputs/submission_sz_cs/reproduction_check.json)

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

**确定性与零误差复现**：`86.28%` Jaccard 对应 `outputs/pace_zone_final_20261203/` 的封存预测。用 `checkpoints/pace_zone/` 中 `72` 份 `nthread=8` `.ubj` 执行 `--mode reload`，全部 `5,978` 行逐行零差异、置信度最大浮点误差 `0.0`。另起进程、换用不同 `PYTHONHASHSEED` 重训，`72/72` 份 `.ubj` 的 SHA-256 与 `checkpoints/pace_zone/manifest.json` 完全一致。[封存预测](outputs/pace_zone_final_20261203/stage1_blind/) · [72 份确定性权重](checkpoints/pace_zone/) · [评测报告](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)

两人协作时，有写权限的成员在本地新建分支（例如 `git switch -c feature/policy-parser`），修改并提交后运行 `git push -u origin HEAD`，再在 GitHub 上向 `main` 发起 Pull Request。使用个人 Fork 的成员可以从自己的仓库分支向本仓库发起 Pull Request。[英文安装与训练说明](README.md)

从一个真实小区看懂整个流程，可以打开[交互式小区案例流程图](docs/references_and_notes/visualizations/zoning-workflow.html)。

---

## 定型主框架：`PACE-Zone` vFinal

[两城三模块方法图](docs/figures/fig1_pace_zone_sz_cs_zh.pdf) · [英文方法图](docs/figures/fig1_pace_zone_sz_cs_en.pdf)

*Policy-Anchored Competition and Expected-Jaccard Decoding*，核心源码 [pace_zone.py](src/multisource_zoning/pace_zone.py)。方法说明见 [方法定稿说明](docs/方法定稿说明.md) 与 [CCF-A 方法包装蓝本](docs/CCF_A_模块化方法包装与实验蓝本_20261201.md)。

- **模块 ① 公开政策编译与锚点场**：通用条款解析器 [policy_clause_parser.py](src/multisource_zoning/policy_clause_parser.py) 与 [policy_road_resolver.py](src/multisource_zoning/policy_road_resolver.py) 基于统一顶层测绘常量（退红线 `25 m`、街坊内蚀 `55 m`、最小有效街坊 `15,000 m²`、路面半宽 `18 m`、路面重叠上限 `15%`、校区邻近容差 `400 m`、局部邻域半径 `3,200 m`）处理递归括号排除、行内 `除…外`、四至道路、双轴有界门控多片区"或"子句与公开共片对，均零硬编码江河或省市地名（水系由通用后缀加 `800 m` 跨度识别）。[geo_network_zoning.py](src/multisource_zoning/geo_network_zoning.py) 与 [spatial_barrier.py](src/multisource_zoning/spatial_barrier.py) 构建同区统一桥隧三维阻隔走廊索引（保留地下暗渠穿过性、豁免高架铁路切碎地面街廓并提取跨河原子桥点）；[policy_cnf.py](src/multisource_zoning/policy_cnf.py) 与 [decoder_constraints.py](src/multisource_zoning/decoder_constraints.py) 编译硬可行边界 `(I_q, E_q, Cl_q)`（含运行期零泄漏软硬排他分层 `stratify_public_exclusions`：保留已证正式排他与字面禁令为硬排除 `0` 违例，先解除 `direct_net_hit >= 0.99` 精确正向点名误封杀，再将政策未知点位上未经证实的静态封闭世界排除降级为软负向证据 `pol_mat[:, :, 3] = 1.0`）与软 Kleene-CNF 可满足指示特征 `sat_ok`，并在统一 `(1.0, 0.0)` 硬公开锚点池上按单核有效阻隔指数衰减（`600 m` 尺度，`3,200 m` 内前 `K = 16` 近邻加同社区锚点指示）计算 `m_reach` 与一阶饱和门控 `psi_q = 1 - exp(-m_reach / tau_0)`。
- **模块 ② 同场竞争与同步遮蔽树打分**：`comp8` 等权单位长度留一竞争算子、`geo_prior24` 政策地理特征（围合与方位采用对称三值 `{-1, 0, +1}`）、`geotopo14` 局部路网拓扑（`3,200 m` 内全量真实阻隔查询），配合 `100%` 同步的 `30%` 学校级遮蔽（同步重算行最大中心化相对列），训练 `SyncRef`、`SyncRef+Geo`、`AnchorFree+Geo` 三分支 × 3 种子 `XGBoost`（正例权重 `sqrt(K) = 4.0`；`AnchorFree+Geo` 清零深圳 `17` 列、长沙 `5` 列全部锚点及派生列，树分裂数为 `0`）。上下文门控 `(tau_0, beta_geo)`（纯查询级 `tau_s = 0`）不再采用手工离散网格，而是在 3 个源区留一源区交叉验证（LOSO OOF）与空间挖空（spatial-hole OOF）边际上通过带界 `L-BFGS-B`（加权 BCE + 多正例非自相残杀 SoftCE + L2 精确解析梯度）连续学出，并以查询自适应空间挖空期望对齐 `(1 - w_hole) * lg_va_nat + w_hole * lg_va_hol`（`w_hole = 1 - psi_va`）及平滑 `* psi` 注意力缩放向模块 ③ 传递源区校准分数。
- **模块 ③ 可学习结构化集合能量解码**：锁定 `(1.0, 0.0)` 硬政策通道，政策明确点位直接输出闭包规则名单，其余点位施加纯物理半径 `1800 m`（`3 × 600 m`，无 `0.25` 阶跃截断）远端锚点裁剪与单一结构化候选池（仅保留 `B = 10, K = 16` 两个候选预算常数：`K = 16` 近邻观测集合、Top-`B` 单校、Top-`B` 前缀集合、组合预算内非连续双校对 `C(k_pair, 2) <= B` 与贪心极大公开共片团）。不设手工计分菜单，也不设 `2%` 多校率阶跃封顶，由无参共轭 Beta-Bernoulli 经验贝叶斯局部制度后验 `pi_free_q = (nu_q * loc_free_multi + pi_dist) / (nu_q + 1)` 驱动局部基数平移 `(1 - pi_free_q) * sh_lk` 与近邻似然调制 `0.5 * (1 + nu_q) * hw_exact`，8 维线性集合能量权重（以源区经验对数似然比 `w_cnf_emp`、`w_sn_emp` 初始化，配全源未知样本率与重要性权重校正）全由同城 3 个源区通过向量化 `L-BFGS-B` 最小化“集合负对数似然 + 可微期望 Jaccard 风险”连续学出。输出期望 Jaccard 置信度 `c_hat_q`：闭合规则（`complete_proved`）以源区 Laplace 平滑经验精确率 `p_rule_src` 融合开放后验期望 Jaccard `p_rule_src + (1 - p_rule_src) * ej_open`（零城市开关且不改预测集合），未证封闭规则（`superset_open`）源区校准与目标端推理统一采用后验期望 Jaccard 置信度。

### 定型盲测成绩（Gate-A `PASSED`，8/8 折，`0` 次已编码硬约束违例、`0` 空集）

| 切片 | 组数 | Jaccard | 组均 Exact（整组全对数） | Set-F1 | J-AURC / Ex-AURC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 两城合并 | 5,807 | **86.28%** | **82.12%（4,765）** | 87.50% | **4.20% / 5.20%** |
| 政策未知难例 | 3,252 | 80.59% | 76.14%（2,473） | 81.90% | 7.23% / 8.88% |
| 政策已知 | 2,555 | 93.53% | 89.74%（2,292） | 94.61% | 1.83% / 2.28% |
| 低密度稀疏 | 432 | 75.04% | 65.05%（281） | 78.30% | 11.16% / 17.04% |
| 深圳 | 2,045 | 82.40% | 70.81%（1,448） | 85.77% | 7.13% / 12.58% |
| 长沙 | 3,762 | 88.39% | 88.28%（3,317） | 88.43% | 2.92% / 2.95% |

两城等权的宏平均 Jaccard 为 `85.40%`。主模型相对 Set-TabM 的组均 Jaccard 高 `1.01` 个百分点（`p=0.0030`），相对归档 `SASetTree` 高 `0.55` 个百分点（`p=0.0348`），将同一可学习解码器直接接入外部 `MGeo` 分数（`MGeo_Plus_Mod3`）使两城 Jaccard 由 `75.07%` 升至 **`82.02%`**（`+6.95` 个百分点，`p<0.0001`）。[评测报告](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md) · [封存账本](outputs/pace_zone_final_20261203/verification/pace_zone_final_ledger.json)

### 固定打分权重的解码与分支对照（5,807 组，10,000 次 1 km 空间分块配对 Bootstrap）

| 对比配置 | Jaccard 差值 [95% 区间] 或置信度风险 | 双侧 `p` |
| :--- | :---: | :---: |
| 完整模型与移除局部近邻参考证据并重学权重的配置（`Abl_NoNeighborVote`） | `+2.03 pp` `[+1.48, +2.64]`（全对率 `+2.49 pp` `[+1.67, +3.39]`） | `<0.0001` |
| 同用边际解码，启用与关闭政策约束（`Abl_MarginalDecoder` 对 `Abl_NoPolicyRules`） | `+0.72 pp` `[+0.30, +1.19]`（全对率 `+1.71 pp` `[+0.90, +2.59]`） | `0.0004` |
| 完整模型与无政策约束的边际解码（`Abl_NoPolicyRules`，同时更换解码方式） | `+1.31 pp` `[+0.75, +1.92]`（全对率 `+2.98 pp` `[+1.96, +4.10]`） | `<0.0001` |
| 三分支融合与只用无锚分支（`Abl_NoSyncRef`） | `+0.47 pp` `[-0.11, +1.05]`（全对率 `+0.36 pp` `[-0.27, +0.99]`，`p=0.2532`） | `0.1128` |
| 可学习结构化集合解码换成边际阈值（`Abl_MarginalDecoder`） | `+0.59 pp` `[+0.21, +0.99]`（全对率 `+1.27 pp` `[+0.67, +1.92]`，`p<0.0001`） | `0.0018` |
| 开放规则把握度取 1.0（`OpenRuleHard1`）vs 期望 Jaccard 把握度 | J-AURC `7.02% → 4.20%`，Ex-AURC `10.47% → 5.20%` | — |

> 说明：`compute_candidate_aware_psi` 保留了可选的候选校锚点因子接口参数 `tau_s`，定型版校准直接固定采用纯查询级门控 `tau_s = 0.0`（`psi_q = 1 - exp(-m_reach / tau_0)`，与对照臂 `PACEZone_XGB_QueryPsi` 逐行完全一致、差值 `0.00 pp`），不引入候选校级门控超参搜索。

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
│   ├── pace_zone.py                   # 模块 ②：PACE-Zone 特征、同步遮蔽 3 分支 XGBoost 与 .ubj 持久化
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
├── data/                              # 深长两城数据（详见 data/DATA_MANIFEST.md）；gold/ 仅 Stage-2 可读
├── checkpoints/                       # pace_zone/ 72 份 .ubj；shenzhen/、changsha/ 24 份历史 Set-TabM 权重
├── outputs/                           # Stage-1 封存预测与 Stage-2 评测报告
└── docs/                              # 方法说明、证据台账与框架图
```

## 历史对照

早期 `Set-TabM` 主方法与 `SA-SetTree` 扩展研究目录下的归档报告基于更早期的样本口径封存，仅在各自归档报告内对照；深长两城 `5,807` 组统一同台复算成绩请直接查阅 [PACE_Zone定型版评测报告.md](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)。[Set-TabM 历史报告](outputs/verification/评测报告.md) · [SA-SetTree 历史报告](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md) · [参照距离历史对照](outputs/reference_distance_xgb/verification/参照距离对照报告.md)
