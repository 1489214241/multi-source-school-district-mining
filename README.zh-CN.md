# 多源学区挖掘

给定一个小区，**PACE-Zone v8** 根据公开招生政策、小区与学校的位置、道路和水系，预测对口学校名单。评测覆盖深圳（龙华、龙岗、光明、坪山）和长沙（天心、芙蓉、雨花、开福）。深圳四区各有独立候选名单，长沙四区共用同一份 251 校目录。每折留出一个区，用同城其余三个区训练和校准。

公开输入共 5,978 个点位，其中 5,909 个有对口学校真值，归入 **5,807 组**（深圳 2,045 组、长沙 3,762 组）。封存定型模型的组均 Jaccard 为 **86.89%**，Jaccard AURC 为 **3.89%**。每组先算学校名单完全正确的点位比例，再按组平均，得到 **82.78%**。整组所有点位都判对的有 **4,803 组，占 82.71%**。所有预测均非空，且满足已编码的硬约束。

仓库内置定型版 **48 份 `.ubj` 权重**（`checkpoints/pace_zone/`，2 城 × 4 折 × 2 分支 × 3 种子，零 `sync_ref`、零 `beta_geo`）、编译好的输入、封存预测和评分代码；早期三分支 v7 版（72 份 `.ubj`）的独立归档压缩包与 SHA-256 复核记录亦保留供溯源核查。[定型版 Gate-A 审计](outputs/pace_zone_final_20261203/verification/gate_a_pace_zone_audit.json) · [下载 v7 归档复现包](https://github.com/1489214241/multi-source-school-district-mining/releases/download/pace-zone-v7-sz-cs-5807/PACE-Zone_SZ-CS_5807.zip) · [v7 独立复核记录](outputs/submission_sz_cs/reproduction_check.json)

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

# 2) 从 48 份 .ubj 确定性重载 Stage-1（约 108 秒，0 次读取 source_supervision/*.npz）
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode reload --stage1-out outputs/my-pace-run/stage1_blind

# 3) （可选）从零重训 48 份 .ubj（约 25 分钟，固定 nthread=8）；写入默认 checkpoints/pace_zone 需显式加 --overwrite-checkpoints
python -B -X utf8 -u scripts/run_pace_zone_stage1.py --mode retrain --ckpt-dir outputs/my-pace-run/ckpt --stage1-out outputs/my-pace-run/stage1_retrain
```

**重跑核验。** 加载仓库内发布的 48 个模型文件（`--mode reload`）后，两种配置在全部 5,978 个点位给出的学校名单和置信度，均与基于冻结树权重重刷校准（`--refresh-calibration`）及从零重新训练（`--mode retrain`）得到的结果逐位完全一致。[封存预测](outputs/pace_zone_final_20261203/stage1_blind/) · [Gate-A 审计记录](outputs/pace_zone_final_20261203/verification/gate_a_pace_zone_audit.json)

两人协作时，有写权限的成员在本地新建分支（例如 `git switch -c feature/policy-parser`），修改并提交后运行 `git push -u origin HEAD`，再在 GitHub 上向 `main` 发起 Pull Request。使用个人 Fork 的成员可以从自己的仓库分支向本仓库发起 Pull Request。[英文安装与训练说明](README.md)

从一个真实小区看懂整个流程，可以打开[交互式小区案例流程图](docs/references_and_notes/visualizations/zoning-workflow.html)。

---

## 定型主框架：`PACE-Zone` v8

[两城三模块方法图](docs/figures/fig1_pace_zone_sz_cs_zh.pdf) · [英文方法图](docs/figures/fig1_pace_zone_sz_cs_en.pdf)

*Policy-Anchored Competition and Expected-Jaccard Decoding*，核心源码 [`pace_zone.py`](src/multisource_zoning/pace_zone.py)。方法说明见 [方法定稿说明](docs/方法定稿说明.md) 与 [CCF-A 方法包装蓝本](docs/CCF_A_模块化方法包装与实验蓝本_20261201.md)。

- **模块 ① 公开政策编译与锚点场**：通用条款解析器 [`policy_clause_parser.py`](src/multisource_zoning/policy_clause_parser.py) 与 [`policy_road_resolver.py`](src/multisource_zoning/policy_road_resolver.py) 基于统一顶层测绘常量（退红线 `25 m`、街坊内蚀 `55 m`、最小有效街坊 `15,000 m²`、路面半宽 `18 m`、路面重叠上限 `15%`、校区邻近容差 `400 m`、局部邻域半径 `3,200 m`）处理递归括号排除、行内 `除…外`、四至道路、双轴有界门控多片区"或"子句与公开共片对，均零硬编码江河或省市地名（水系由通用后缀加 `800 m` 跨度识别），并完整融通白名单内 `policy.csv` 与原始公告 `raw/{district}/policy.json`（补齐漏拷楼盘名单、地图范围说明及曾用名学校唯一对齐，同时以语境安全正向匹配区分“东至某小区/某路以北”边界词与真实招收点名）。[`geo_network_zoning.py`](src/multisource_zoning/geo_network_zoning.py) 与 [`spatial_barrier.py`](src/multisource_zoning/spatial_barrier.py) 构建同区统一桥隧三维阻隔走廊索引（保留地下暗渠穿过性、豁免高架铁路切碎地面街廓并提取跨河原子桥点）；[`policy_cnf.py`](src/multisource_zoning/policy_cnf.py) 与 [`decoder_constraints.py`](src/multisource_zoning/decoder_constraints.py) 编译硬可行边界 `(I_q, E_q, Cl_q)`（含运行期零泄漏软硬排他分层 `stratify_public_exclusions` 与 `attach_public_cozone_to_packs`：仅跳过已证完备闭合规则 `complete_proved`，保留已证正式排他与字面禁令为硬排除 `0` 违例，按核实的正向点名、明确排除和整段覆盖更新候选资格并对 `verified_pos_lift_pairs` 同步置 `elig_s = True`；对因闭环内、条款显式覆盖或地名直连命中解除静态排除的候选不再打 `pol_mat[:, :, 3] = 1.0` 软负向惩罚，仅对缺乏正向依据的未证封闭世界静态排除打软负向标记）与软 Kleene-CNF 可满足指示特征 `sat_ok`，并在统一 `(1.0, 0.0)` 硬公开锚点池上按单核有效阻隔指数衰减（`600 m` 尺度，`3,200 m` 内前 `K = 16` 近邻加同社区锚点指示）计算 `m_reach` 与一阶饱和门控 `psi_q = 1 - exp(-m_reach / tau_0)`。
- **模块 ② 同场竞争与同步遮蔽极简双树打分**：`comp8` 等权单位长度留一竞争算子、`geo_prior24` 政策地理特征（分期、分区与门牌范围的点名，以及围合与方位，均采用对称三值 `{-1, 0, +1}`）、`geotopo14` 局部路网拓扑（`3,200 m` 内全量真实阻隔查询），配合 `100%` 同步的 `30%` 学校级遮蔽（同步重算行最大中心化相对列），仅训练 `SyncRef+Geo`（`sync_geo`）与 `AnchorFree+Geo`（`af_geo`）双分支 × 3 种子 `XGBoost`（共 `48` 份 `.ubj`，零 `SyncRef` 分支；正例权重 `sqrt(K) = 4.0`；`AnchorFree+Geo` 清零深圳 `17` 列、长沙 `5` 列全部锚点及派生列，树分裂数为 `0`）。上下文门控彻底消除第二参数 `beta_geo`、离散网格、`1.8 km` 空间挖空验证、多正例对比损失与近邻注意力矩阵交接，仅在 3 个源区留一源区交叉验证（LOSO OOF）边际上通过带界 `L-BFGS-B`（纯加权二分类交叉熵 + L2 精确解析梯度，`hole_weight = 0.0`、`w_nce = 0.0`、`tau_s = 0.0`）连续学出唯一可达度标量 `tau_0`，按 `lg = psi_q * lg_geo + (1 - psi_q) * lg_af` 融合两棵树对数赔率并直接交接给模块 ③。
- **模块 ③ 可学习结构化集合能量解码**：锁定 `(1.0, 0.0)` 硬政策通道，已证完备闭合规则点位（`complete_proved = True`）直接输出闭包规则名单，未证封闭规则点位（`superset_open`，以已知规则校为必含下界 `inc_sets`）与无规则点位统一施加纯物理半径 `1800 m`（`3 × 600 m`，无 `0.25` 阶跃截断）远端锚点裁剪与单一结构化候选池（保留 `B = 10, K = 16` 候选预算常数：`K = 16` 近邻观测集合、必含基座 `Cl(inc)`，以及仅在扣除必含集 `inc` 后的自由候选校 `free` 上排序提名的 Top-`B` 单校、Top-`B` 前缀集合、组合预算双校对 `C(k_pair, 2) <= B`，外加带枢轴 Bron-Kerbosch 种子锚定精确极大公开共片团及 `inc` 兼容极大团）。不设手工计分菜单、`2%` 多校率阶跃封顶或 `local_ref_k <= 5.0` 截断（对 `tgt_free` 设平滑上界 `n_f^2 / (n_f + 1)`），由共轭 Beta-Bernoulli 经验贝叶斯局部制度后验 `pi_free_q = clip((nu_q * loc_free_multi + pi_dist) / (nu_q + 1), 1e-4, 0.98)` 驱动自由候选局部基数平移 `(1 - pi_free_q) * sh_lk`；近邻似然采用纯指数衰减 `prox_scale = nu_q`，全覆盖候选（`k_u = 0`）取精确观测投票 `nu_q * hyp_weights[C]`，含 `k_u >= 1` 所无锚点覆盖校的结构性删失候选按已覆盖子集边缘投影乘以本区可行校最大熵均匀先验 `nu_q * base_proj * (1 / max(2, |A_q|))^k_u`（跨区词表拼接严格不变）。8 维线性集合能量权重改用候选池特征加权均方根 `rms` 等方差标准化（阈值偏移项采用精确逻辑斯谛原点导数 `scale[1] = 1/4`）与全源未知样本学出的三项经验贝叶斯先验中心 `(w_lo_emp, w_cnf_emp, w_sn_emp)`（其中 `w_lo_emp` 由组等权两参数 Platt 校准估计，八折 `0 / 8` 触碰上界），由同城 3 个源区通过向量化 `L-BFGS-B` 最小化“集合负对数似然 + 可微期望 Jaccard 风险”连续学出并同时完成开放规则超集补全。输出全期望 Jaccard 置信度 `c_hat_q`：在全量 3 源区 `tr_idx U va_idx` 上按组等权估计闭合规则精确率 `p_rule_src` 与开放规则基座包含率 `p_open_base_src`，解锁开放视图同步剥离 `rule_known` 与规则派生的 `inc_sets`；闭合规则取 `p_rule_src + (1 - p_rule_src) * ej_open`，未证封闭规则（`superset_open`）统一按全期望公式取 `p_open_base_src * conf_locked + (1 - p_open_base_src) * ej_open`，非规则单候选退化点位取无条件伯努利期望 Jaccard（硬排除校概率严格置 `0.0`）。

### 定型盲测成绩（Gate-A `PASSED`，8/8 折，`48` 份 `.ubj`，`0` 次已编码硬约束违例、`0` 空集）

| 切片 | 组数 | Jaccard | 组均 Exact（整组全对数） | Set-F1 | J-AURC / Ex-AURC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 两城合并 | 5,807 | 86.89% | 82.78%（4,803） | 88.04% | 3.89% / 4.98% |
| 政策未知难例 | 3,252 | 81.11% | 76.70%（2,491） | 82.38% | 6.85% / 8.36% |
| 政策已知 | 2,555 | 94.25% | 90.52%（2,312） | 95.26% | 1.87% / 2.39% |
| 低密度稀疏 | 432 | 75.61% | 64.81%（280） | 78.98% | 10.88% / 17.18% |
| 深圳 | 2,045 | 83.90% | 72.57%（1,484） | 87.05% | 5.79% / 11.16% |
| 长沙 | 3,762 | 88.52% | 88.34%（3,319） | 88.58% | 2.95% / 2.97% |

两城等权的宏平均 Jaccard 为 `86.21%`。相对同打分权重的边际阈值解码（`Abl_MarginalDecoder`），模块 ③ 在多校联招普遍的深圳将组均 Jaccard 由 `81.03%` 提升至 **`83.90%`**（`+2.87` 个百分点，全对组 `1,379 → 1,484`），同时在单校划片为主的长沙实现点预测无损保底（`88.45% → 88.52%`，全对组 `3,311 → 3,319`），并通过全期望风险证书将两城 J-AURC / Ex-AURC 由开放规则硬置 `1.0` 时的 `6.37% / 9.76%` 降至 **`3.89% / 4.98%`**。主模型相对 Set-TabM 的组均 Jaccard 高 `1.62` 个百分点（`p<0.0001`），相对归档 `SASetTree` 高 `1.16` 个百分点（`p=0.0010`），将同一可学习解码器直接接入外部 `MGeo` 分数（`MGeo_Plus_Mod3`）使两城 Jaccard 由 `75.07%` 升至 **`81.92%`**（`+6.85` 个百分点，`p<0.0001`）。[评测报告](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md) · [封存账本](outputs/pace_zone_final_20261203/verification/pace_zone_final_ledger.json)

### 固定打分权重的解码与分支对照（5,807 组，10,000 次 1 km 空间分块配对 Bootstrap）

| 对比配置 | Jaccard 差值 [95% 区间] 或置信度风险 | 双侧 `p` |
| :--- | :---: | :---: |
| 完整模型与移除局部近邻参考证据并重学权重的配置（`Abl_NoNeighborVote`） | `+2.73 pp` `[+2.07, +3.46]`（组均 Exact 差值 `+3.08 pp`） | `<0.0001` |
| 同用边际解码，启用与关闭政策约束（`Abl_MarginalDecoder` 对 `Abl_NoPolicyRules`） | `+0.53 pp` `[+0.13, +0.95]`（组均 Exact 差值 `+1.39 pp`） | `0.0094` |
| 完整模型与无政策约束的边际解码（`Abl_NoPolicyRules`，同时更换解码方式） | `+1.58 pp` `[+1.04, +2.18]`（组均 Exact 差值 `+3.33 pp`） | `<0.0001` |
| 双分支融合与只用无锚分支（`Abl_NoSyncRef`） | `+0.73 pp` `[+0.12, +1.38]`（组均 Exact 差值 `+0.70 pp`） | `0.0176` |
| 可学习结构化集合解码换成边际阈值（`Abl_MarginalDecoder`） | `+1.05 pp` `[+0.59, +1.55]`（组均 Exact 差值 `+1.95 pp`） | `<0.0001` |
| 开放规则把握度取 1.0（`OpenRuleHard1`）vs 期望 Jaccard 把握度 | J-AURC `6.37% → 3.89%`，Ex-AURC `9.76% → 4.98%` | — |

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
│   ├── pace_zone.py                   # 模块 ②：PACE-Zone 特征、同步遮蔽双分支 XGBoost 与 .ubj 持久化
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
├── checkpoints/                       # pace_zone/ 48 份 .ubj；shenzhen/、changsha/ 24 份历史 Set-TabM 权重
├── outputs/                           # Stage-1 封存预测与 Stage-2 评测报告
└── docs/                              # 方法说明、证据台账与框架图
```

## 历史对照

早期 `Set-TabM` 主方法与 `SA-SetTree` 扩展研究目录下的归档报告基于更早期的样本口径封存，仅在各自归档报告内对照；深长两城 `5,807` 组统一同台复算成绩请直接查阅 [`PACE_Zone定型版评测报告.md`](outputs/pace_zone_final_20261203/verification/PACE_Zone定型版评测报告.md)。[Set-TabM 历史报告](outputs/verification/评测报告.md) · [SA-SetTree 历史报告](outputs/custom_tree_study_20261130/verification/魔改集合树实验报告.md) · [参照距离历史对照](outputs/reference_distance_xgb/verification/参照距离对照报告.md)
