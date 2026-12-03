# `data/` 数据目录一页导览

本目录按**“人直接看的统一总表 / 三城对称原始数据 / 模型直接读的编译输入 / Stage-2 物理隔离官方真值”**四层结构组织，三座城市（深圳、长沙、杭州，共 12 个行政区）的文件命名与层级 **100% 统一**，彻底剥离了历史开发过程中的中间执行日志、重复副本与旧版子集。

---

## 一、目录结构总览（三城十二区完全同构）

```text
data/
├── DATA_MANIFEST.md                       # 本文件：数据目录结构与样本量对账总表
├── tabular_catalog/                       # 【最直观入口】三城十二区统一 CSV 标准总表（Excel / Pandas 直接打开）
│   ├── README.md                          # 三张表字段说明与关联方式
│   ├── datapackage.json                   # Frictionless 标准字段定义与 SHA-256 校验
│   ├── sites.csv                          # 三城 12 区全部 9,637 个待判小区代表点总表
│   ├── schools.csv                        # 三城 12 区全部 772 所候选学校总表
│   └── policy.csv                         # 三城 12 区全部 1,122 条逐校招生政策条款总表
│
├── {shenzhen, changsha, hangzhou}/        # 三座城市目录（内部结构 100% 相同）
│   ├── raw/                               # ① 纯原始采集数据（仅含政策、学校、小区楼栋、地图 4 类原始信息）
│   │   ├── map/                           #    地图空间要素：osm_lines.pkl（OSM 道路/河流/行政边界折线）等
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
    ├── tabular_labels/                    # 三城十二区统一 CSV 真值总表（labels.csv + label_status.csv）
    ├── shenzhen/                          # 深圳四区：source_labels/ + <行政区>/{官方学区范围.json, 小区_学校Gold.json} + map_layers/
    ├── changsha/                          # 长沙四区：changsha_complete_gold.json + <行政区>/小区_学校Gold.json
    └── hangzhou/                          # 杭州四区：<行政区>/{官方学区范围.json, 小区_学校Gold.json} + audit_metadata/
```

### 一分钟看懂数据怎么串起来：两个真实小区追踪

在深圳龙华区，同一小区的 `site_id` 贯穿点位表、编译包、封存预测和官方地图标签。学校用 `school_id` 关联，下表校名可在[学校总表](tabular_catalog/schools.csv)查到。

| 从哪里查 | 珑门 · `bd09:a8fef3a62a03af6fae773137` | 鸿荣源尚峻御园 · `bd09:c1486861cd17467ee9af8392` |
|---|---|---|
| ① 公开档案 · [点位](tabular_catalog/sites.csv)、[政策条款](tabular_catalog/policy.csv) | 龙华区第三外国语学校（小学部）、龙华区教育科学研究院附属学校（小学部）的条款均在末尾写明“珑门”。 | 龙华区条款中未直接出现“鸿荣源尚峻御园”。 |
| ② 编译证据 · [龙华区规则包](shenzhen/compiled_v13/龙华区_pack.pkl.gz) | 两所点名学校均列入必含集合。规则仍允许纳入其他学校（`rule_known=False`）。 | 必含集合为空。最近校区是华东师范大学附属深圳龙华学校教育集团（小学部），约 217 米。社区范围还与龙华区和平实验小学、龙华区龙胜实验学校（小学部）相容。 |
| ③ Stage-1 · [封存预测](../outputs/stage1_blind/predictions/predictions_shenzhen_pure_policy.json) | 基线 `B0_PolicyOnly` 和主模型 `SetTabM_AutoRegime` 都输出了两所点名学校。 | 基线只选最近的华东师大附属深圳龙华学校教育集团（小学部）。主模型同时选入和平实验小学和龙胜实验学校，共 3 所。 |
| ④ Stage-2 · [标签状态](gold/tabular_labels/label_status.csv)、[官方地图归属](gold/tabular_labels/labels.csv) | 地图覆盖 4 所，含两所点名学校，另有龙华区福城实验学校（小学部）和龙华区观澜第二中学教育集团龙澜学校（小学部）。两种预测的 Jaccard 均为 2/4，Exact 均为 0。 | 地图覆盖上述 3 所。基线的 Jaccard 为 1/3、Exact 为 0，主模型的 Jaccard 为 3/3、Exact 为 1。 |

珑门展示了政策点名与地图归属的差别。政策给出必含学校，预测封存后才用地图核对完整集合。鸿荣源尚峻御园展示了最近校基线与集合预测的差别。主模型的输入包含周边政策锚点及道路、水系阻隔特征，单个案例无法判定哪项特征使预测命中。

---

## 二、我们到底保存了哪 4 类原始信息？（`raw/` 与 `tabular_catalog/`）

| 原始信息类别 | 分区原始文件（`<city>/raw/`） | 跨城统一 CSV（`tabular_catalog/`） | 保存的具体内容 |
|---|---|---|---|
| **1. 招生政策** | `<区>/policy.json` · `<区>/policy_text.txt` | [policy.csv](tabular_catalog/policy.csv)（`1,122` 条） | 每所公办小学官方公布的划片文字（如点名小区、所属社区、四至道路/河流边界、入学备注）及出处 |
| **2. 学校信息** | `<区>/schools.json` | [schools.csv](tabular_catalog/schools.csv)（`772` 所） | 候选学校/校区的唯一编号、标准校名、所属行政区、米制投影坐标（`x, y`）与经纬度 |
| **3. 小区与楼栋** | `<区>/sites.json` · `<区>/buildings.json` | [sites.csv](tabular_catalog/sites.csv)（`9,637` 行） | 待判小区代表点（`sites.json`）及合并前的原始楼栋采集记录、别名与坐标（`buildings.json`） |
| **4. 地图要素** | `map/osm_lines.pkl`（深圳另附 [roads_osm.json](shenzhen/raw/map/roads_osm.json)、[admin_boundaries.json.gz](shenzhen/raw/map/admin_boundaries.json.gz)、[community_points.json](shenzhen/raw/map/community_points.json)） | — | 从 OpenStreetMap 提取的道路、河流/水系、行政/街道边界折线矢量与社区点位 |

---

## 三、模型运行与评测实际读取哪些文件？

1. **Stage-1 盲态训练与预测**（`scripts/run_stage1_blind.py`，受 `audit_guard.py` 审计钩子保护）：
   - 仅读取三城 `compiled_v13/`（`12` 个区的 `*_pack.pkl.gz`、`*_neural.npz` 及深圳 [policy_cnf_schools.json](shenzhen/compiled_v13/policy_cnf_schools.json)）与非目标源区的 `source_supervision/<源区>.npz`。
   - **零访问 `data/gold/`**，零访问目标区真值。
2. **Stage-2 独立门禁审计与全量评测**（`scripts/run_stage2_evaluate.py`）：
   - **深圳**：读取 [source_labels/](gold/shenzhen/source_labels) 四区真值及 SHA-256 锁（[source_labels_sha256.json](gold/shenzhen/source_labels_sha256.json)）。
   - **长沙**：读取 [changsha_complete_gold.json](gold/changsha/changsha_complete_gold.json) 四区完整核验真值。
   - **杭州**：读取 `gold/hangzhou/<区>/官方学区范围.json` 与 `raw/<区>/{sites.json, buildings.json}` 实时重放 `STRtree` 点落面，并与 `gold/hangzhou/<区>/小区_学校Gold.json` 逐点对账。

---

## 四、三城十二区样本量对账表

本表对应当前 PACE-Zone 评测。深圳使用该次实验封存的[四区标签](../outputs/深圳Gold去防御修复_20261202/dropin_gold_shenzhen/source_labels/)。公开版原始政策材料省略了招生咨询手机号码，地理范围、学校标识和模型输入表均予以保留。

| 城市 | 涵盖行政区（4 区/城） | 投影坐标系 | 候选学校数 | Stage-1 待判点位行数（`sites.csv`） | Stage-2 官方评测真值规模 |
|---|---|---:|---:|---:|---:|
| **深圳** | 龙华区、龙岗区、光明区、坪山区 | `EPSG:32650` | `281` | `2,047` 行 | **`2,045` 组**（`2,045` 行） |
| **长沙** | 天心区、芙蓉区、雨花区、开福区 | `EPSG:32649` | `251` | `3,931` 行 | **`3,762` 组**（`3,864` 行） |
| **杭州** | 拱墅区、萧山区、富阳区、临安区 | `EPSG:32651` | `240` | `3,659` 行 | **`2,665` 组**（`2,684` 条记录） |
| **合计** | **三城十二区** | — | **`772` 所** | **`9,637` 行** | **`8,472` 组（`8,593` 条核验记录）** |
