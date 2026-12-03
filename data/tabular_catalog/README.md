# 三城十二区公开标准总表（`tabular_catalog/`）

本目录将**深圳、长沙、杭州**三座城市（12 个行政区）的全部公开输入整理成三张结构统一的 UTF-8 CSV 表，可直接用 Excel、Python（`pandas`）或 R 打开浏览，也可供同协议大语言模型（LLM）或外部基线直接读取。字段类型、主外键与文件 SHA-256 校验值定义见 [datapackage.json](datapackage.json)。

> 官方标准答案（真值标签）因 Stage-1 盲测物理隔离要求，单独存放在 [../gold/tabular_labels/](../gold/tabular_labels/README.md)。

## 一、三张表分别存什么？

| 文件 | 行数 | 每行代表什么 | 主键 |
|---|---:|---|---|
| [sites.csv](sites.csv) | `9,637` | 一个待判小区代表点，与模型输入行 `row_index` 对应。深圳 `2,047` 行，长沙 `3,931` 行，杭州 `3,659` 行。 | `district + site_id` |
| [schools.csv](schools.csv) | `772` | 一所候选公办小学或校区（与模型候选学校轴 `column_index` 一一对应：深圳 `281` + 长沙 `251` + 杭州 `240`） | `district + school_id` |
| [policy.csv](policy.csv) | `1,122` | 一条逐校公开招生划片条款（含条款类型 `kind`、政策原文 `text`、年份 `year` 与出处 `source`） | `district + school_id + entry` |

## 二、关键字段与连接方式

1. **表间关联**：
   - `policy.csv` 通过 `district + school_id` 关联 [schools.csv](schools.csv) 的对应学校；
   - 如需在赛后评测阶段对照官方真值，用 [sites.csv](sites.csv) 的 `district + site_id` 关联 [../gold/tabular_labels/label_status.csv](../gold/tabular_labels/label_status.csv) 与 [../gold/tabular_labels/labels.csv](../gold/tabular_labels/labels.csv)。
2. **坐标单位与投影系**：
   - `x`、`y` 为米制 UTM 投影坐标（深圳 `epsg = 32650`，长沙 `epsg = 32649`，杭州 `epsg = 32651`），可直接计算欧氏距离；如需经纬度坐标，可查阅各城市 `../<city>/raw/<区>/sites.json` 与 `schools.json`。
3. **分组与行政区说明**：
   - `group_id` 表示同楼盘/同小区组标识（主评测以组为单位等权计分，训练与参考池严格执行跨组隔离 `group_id(u) != group_id(q)`）；
   - `district` 为模型输入所在行政区分区，`administrative_district` 为住宅点实际所属行政区（含长沙 36 条区界订正记录）。
