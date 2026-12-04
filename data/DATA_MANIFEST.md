# `data/` 数据目录一页导览

本目录按**“人直接看的统一总表 / 两城对称原始数据 / 模型直接读的编译输入 / Stage-2 物理隔离官方真值”**四层结构组织，两座城市（深圳、长沙，共 8 个行政区）的文件命名与层级 **100% 统一**，评测真值严格锁死在 **`5,807` 组**（深圳 `2,045` 组 + 长沙 `3,762` 组）。

---

## 一、目录结构总览（两城八区完全同构）

```text
data/
├── DATA_MANIFEST.md                       # 本文件：数据目录结构与样本量对账总表
├── tabular_catalog/                       # 【最直观入口】两城八区统一 CSV 标准总表（Excel / Pandas 直接打开）
│   ├── README.md                          # 三张表字段说明、列序映射约定与关联方式
│   ├── datapackage.json                   # Frictionless 标准字段定义与 SHA-256 校验
│   ├── sites.csv                          # 两城 8 区全部 5,978 个待判小区代表点总表
│   ├── schools.csv                        # 两城 8 区全部 532 所候选学校总表
│   └── policy.csv                         # 两城 8 区全部 882 条逐校招生政策条款总表
│
├── {shenzhen, changsha}/                  # 两座城市目录（内部结构 100% 相同）
│   ├── raw/                               # ① 纯原始采集数据（仅含政策、学校、小区楼栋、地图 4 类原始信息）
│   │   ├── map/                           #    地图空间要素：osm_lines.pkl（含 wid/cls/name/xy/tunnel/bridge）等
│   │   └── <行政区>/                      #    每个区固定 5 个文件：
│   │       ├── policy.json                #      - 官方逐校招生政策结构化原文
│   │       ├── policy_text.txt            #      - 官方逐校招生政策可读纯文本（点开即可阅读）
│   │       ├── schools.json               #      - 候选学校列表、地址与坐标
│   │       ├── sites.json                 #      - 待判小区代表点（坐标组，与模型行号一一对应）
│   │       └── buildings.json             #      - 原始采集楼栋/小区档案（含原始坐标与别名）
│   ├── compiled_v13/                      # ② 模型编译输入（Stage-1 直接读取的规则包 *_pack.pkl.gz 与特征张量 *_neural.npz）
│   └── source_supervision/                # ③ 留一区源监督标签（<行政区>.npz，Stage-1 仅允许读取 3 个源区，目标区硬拦截）
│
└── gold/                                  # ④ 官方标准答案（Stage-1 全程物理拦截，仅 Stage-2 评测读取）
    ├── tabular_labels/                    # 两城八区统一 CSV 真值总表（label_status.csv: 5,978 行；labels.csv: 8,881 行）
    ├── source_split_manifest.json         # 8 区源训练/源验证组级切分清单（供 Stage-0 重建监督包复现验证）
    ├── shenzhen/                          # 深圳四区：source_labels/ + source_labels_sha256.json + <行政区>/{官方学区范围.json, 小区_学校Gold.json} + map_layers/
    └── changsha/                          # 长沙四区：changsha_complete_gold.json + <行政区>/小区_学校Gold.json
```

### 一分钟看懂数据怎么串起来：两个真实小区追踪

在深圳龙华区，同一小区的 `site_id` 贯穿点位表、编译包、封存预测和官方地图标签。学校用 `school_id` 关联，下表校名可在[学校总表](tabular_catalog/schools.csv)查到。

| 从哪里查 | 珑门 · `bd09:a8fef3a62a03af6fae773137` | 鸿荣源尚峻御园 · `bd09:c1486861cd17467ee9af8392` |
|---|---|---|
| ① 公开档案 · [点位](tabular_catalog/sites.csv)、[政策条款](tabular_catalog/policy.csv) | 龙华区第三外国语学校（小学部）、龙华区教育科学研究院附属学校（小学部）的条款均在末尾写明“珑门”。 | 龙华区条款中未直接出现“鸿荣源尚峻御园”。 |
| ② 编译证据 · [龙华区规则包](shenzhen/compiled_v13/龙华区_pack.pkl.gz) | 两所点名学校均列入必含集合。规则仍允许纳入其他学校（`rule_known=False`）。 | 必含集合为空。最近校区是华东师范大学附属深圳龙华学校教育集团（小学部），约 217 米。社区范围还与龙华区和平实验小学、龙华区龙胜实验学校（小学部）相容。 |
| ③ Stage-1 · [封存预测](../outputs/pace_zone_final_20261203/stage1_blind/predictions/predictions_shenzhen_pure_policy.json) | 基线 `B0_PolicyOnly` 和树集成模型均包含两所公开点名学校。 | 基线只选最近的华东师大附属深圳龙华学校教育集团（小学部）；多源集合模型结合邻域参照与集合解码输出完整候选集合。 |
| ④ Stage-2 · [标签状态](gold/tabular_labels/label_status.csv)、[官方地图归属](gold/tabular_labels/labels.csv) | 地图覆盖 4 所，含两所点名学校，另有龙华区福城实验学校（小学部）和龙华区观澜第二中学教育集团龙澜学校（小学部）。 | 地图覆盖上述 3 所学校。 |

---

## 二、我们保存了哪 4 类原始公开信息？（`raw/` 与 `tabular_catalog/`）

| 原始信息类别 | 分区原始文件（`<city>/raw/`） | 跨城统一 CSV（`tabular_catalog/`） | 保存的具体内容 |
|---|---|---|---|
| **1. 招生政策** | `<区>/policy.json` · `<区>/policy_text.txt` | [policy.csv](tabular_catalog/policy.csv)（`882` 条） | 每所公办小学官方公布的划片文字（如点名小区、所属社区、四至道路/河流边界、入学备注）及出处 |
| **2. 学校信息** | `<区>/schools.json` | [schools.csv](tabular_catalog/schools.csv)（`532` 所） | 候选学校/校区的唯一编号、标准校名、所属行政区、米制投影坐标（`x, y`）与经纬度 |
| **3. 小区与楼栋** | `<区>/sites.json` · `<区>/buildings.json` | [sites.csv](tabular_catalog/sites.csv)（`5,978` 行） | 待判小区代表点（`sites.json`）及合并前的原始楼栋采集记录、别名与坐标（`buildings.json`） |
| **4. 地图要素** | `map/osm_lines.pkl`（深圳另附 [roads_osm.json](shenzhen/raw/map/roads_osm.json)、[admin_boundaries.json.gz](shenzhen/raw/map/admin_boundaries.json.gz)、[community_points.json](shenzhen/raw/map/community_points.json)） | — | 从 OpenStreetMap 提取的道路、铁路、河流/水系折线矢量（均含 `wid, cls, name, xy, tunnel, bridge` 字段）及行政边界/社区点位 |

---

## 三、模型运行、监督重建与评测实际读取哪些文件？

0. **Stage-0 监督包构建与零泄漏契约核验**（`scripts/build_sz_cs_supervision_and_verify_packs.py`）：
   - 从 `raw/`、`tabular_catalog/`、`compiled_v13/` 与 `data/gold/` 一键重建并校验深圳 `osm_lines.pkl`（含 `tunnel/bridge` 标记）与两城 8 区 `source_supervision/*.npz`，并对 `compiled_v13/*_pack.pkl.gz` 与 `*_neural.npz` 执行完整零泄漏代数契约审计。
1. **Stage-1 盲态训练与预测**（`scripts/run_pace_zone_stage1.py` / `scripts/run_stage1_blind.py`，受 `audit_guard.py` 严格白名单钩子保护）：
   - 仅读取公开表 `tabular_catalog/`、两城 `raw/`、`compiled_v13/`（`8` 个区的 `*_pack.pkl.gz`、`*_neural.npz` 及深圳 [policy_cnf_schools.json](shenzhen/compiled_v13/policy_cnf_schools.json)），以及在 `train_source` 阶段读取非目标源区的 `source_supervision/<源区>.npz`。
   - **零访问 `data/gold/`**，零访问当前目标区 `source_supervision/<目标区>.npz`，零访问任何历史输出备份。
2. **Stage-2 独立门禁审计与全量评测**（`scripts/run_pace_zone_stage2.py`）：
   - **深圳**：统一读取 [gold/shenzhen/source_labels/](gold/shenzhen/source_labels) 四区权威真值，并强制核验 SHA-256 锁（[source_labels_sha256.json](gold/shenzhen/source_labels_sha256.json)）。
   - **长沙**：统一读取 [gold/changsha/changsha_complete_gold.json](gold/changsha/changsha_complete_gold.json) 四区完整核验真值（各单区 `小区_学校Gold.json` 已与之 100% 同步）。

---

## 四、两城八区样本量对账表

公开版原始政策材料省略了招生咨询手机号码，地理范围、学校标识和模型输入表均完整保留。两城八区 `source_supervision/*.npz` 与 Stage-2 官方评测真值在全部 `5,909` 行 / `5,807` 组上 **100% 零行差、零标签差、零跨组切分泄漏**。

| 城市 | 涵盖行政区（4 区/城） | 投影坐标系 | 候选学校数 | Stage-1 待判点位行数（`sites.csv`） | Stage-2 官方评测真值规模 |
|---|---|---:|---:|---:|---:|
| **深圳** | 龙华区、龙岗区、光明区、坪山区 | `EPSG:32650` | `281` | `2,047` 行 | **`2,045` 组**（`2,045` 行，`5,004` 条正例关系） |
| **长沙** | 天心区、芙蓉区、雨花区、开福区 | `EPSG:32649` | `251` | `3,931` 行 | **`3,762` 组**（`3,864` 行，`3,877` 条正例关系） |
| **合计** | **两城八区** | — | **`532` 所** | **`5,978` 行** | **`5,807` 组（`5,909` 行，`8,881` 条正例关系）** |
