# 两城八区公开标准总表（`tabular_catalog/`）

本目录将**深圳、长沙**两座城市（8 个行政区）的全部公开输入整理成三张结构统一的 UTF-8 CSV 表，可直接用 Excel、Python（`pandas`）或 R 打开浏览，也可供同协议大语言模型（LLM）或外部基线直接读取。字段类型、主外键与文件 SHA-256 校验值定义见 [datapackage.json](datapackage.json)。

> 官方标准答案（真值标签）因 Stage-1 盲测物理隔离要求，单独存放在 [../gold/tabular_labels/](../gold/tabular_labels/README.md)。

## 一、三张表分别存什么？

| 文件 | 行数 | 每行代表什么 | 主键 |
|---|---:|---|---|
| [sites.csv](sites.csv) | `5,978` | 一个待判小区代表点，与各区模型输入行 `row_index` 一一对应。深圳 `2,047` 行（龙华 `628`、龙岗 `1,145`、光明 `167`、坪山 `107`），长沙 `3,931` 行（天心 `832`、芙蓉 `880`、雨花 `1,297`、开福 `922`）。 | `district + site_id` |
| [schools.csv](schools.csv) | `532` | 一所候选公办小学或校区。深圳 `281` 所（龙华 `71`、龙岗 `131`、光明 `48`、坪山 `31`），长沙 `251` 所（天心 `53`、芙蓉 `38`、雨花 `94`、开福 `66`）。 | `district + school_id` |
| [policy.csv](policy.csv) | `882` | 一条逐校公开招生划片条款（含条款类型 `kind`、政策原文 `text`、年份 `year` 与出处 `source`）：深圳 `282` 条，长沙 `600` 条。 | `district + school_id + entry` |

## 二、关键字段、学校列序映射约定与连接方式

1. **表间关联**：
   - `policy.csv` 通过 `district + school_id` 关联 [schools.csv](schools.csv) 的对应学校；
   - 如需在 Stage-2 独立评测阶段对照官方真值，用 [sites.csv](sites.csv) 的 `district + site_id` 关联 [../gold/tabular_labels/label_status.csv](../gold/tabular_labels/label_status.csv) 与 [../gold/tabular_labels/labels.csv](../gold/tabular_labels/labels.csv)。
2. **`schools.csv` 区内 `column_index` 与编译包 `*_pack.pkl.gz` 候选学校轴映射约定**：
   - **深圳四区（区内闭池）**：各区编译包仅含本区 `n_d` 所候选学校，`schools.csv` 的 `column_index`（`0 .. n_d - 1`）与编译包 `pack["school_ids"]` 下标完全一致。
   - **长沙四区（全市 `251` 校共享候选池 + 本区优先块轮转顺序）**：`schools.csv` 中每个区的 `column_index` 按区内重置为 `0 .. n_d - 1`（天心 `0..52`、芙蓉 `0..37`、雨花 `0..93`、开福 `0..65`）；而长沙每个区的 `*_pack.pkl.gz` 均包含全市全部 `251` 所候选学校，采用**本区置前块轮转顺序**：前 `0 .. n_d - 1` 列严格对应本区 `schools.csv` 的 `0 .. n_d - 1` 顺序，后 `n_d .. 250` 列按 `['天心区', '芙蓉区', '雨花区', '开福区']` 剔除本区后的固定顺序依次拼接其余三区各自的 `0 .. n_{d'} - 1` 学校。跨区对齐时应始终以 `school_id`（即 `pack["school_ids"]`）为准。
3. **坐标单位与投影系**：
   - `x`、`y` 为米制 WGS-84 UTM 投影坐标（深圳 `epsg = 32650`，长沙 `epsg = 32649`），可直接计算欧氏距离；如需经纬度坐标，可查阅各城市 `../<city>/raw/<区>/sites.json` 与 `schools.json`。
4. **分组与行政区说明**：
   - `group_id` 表示同楼盘/同小区组标识（主评测以组为单位等权计分，共 `5,807` 组 = 深圳 `2,045` 组 + 长沙 `3,762` 组；训练、验证切分与参考池严格执行跨组隔离 `group_id(u) != group_id(q)`）；
   - `district` 为模型输入所在分区，`administrative_district` 为住宅点实际所属行政区（含长沙跨区界订正记录）。
