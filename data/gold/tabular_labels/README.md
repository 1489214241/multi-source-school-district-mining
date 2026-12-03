# 三城十二区官方归属真值标准表（`gold/tabular_labels/`）

本目录与公开输入总表 [../../tabular_catalog/](../../tabular_catalog/README.md) 一一对应，保存三城十二区（深圳、长沙、杭州）的官方学区归属标准答案。Stage-1 盲态运行期间由 `audit_guard.py` 全程禁止读取，仅用于 Stage-2 评测与数据分析。字段与 SHA-256 校验见 [datapackage.json](datapackage.json)。

## 表结构说明

| 文件 | 行数 | 含义与状态说明 |
|---|---:|---|
| [label_status.csv](label_status.csv) | `9,637` | 每行对应一个代表点。`mapped` 共 `8,575` 个，含深圳 `2,045`、长沙 `3,864`、杭州 `2,666`。其余 `1,055` 个标为 `missing`，`5` 个标为 `unmapped`，`2` 个标为 `non_residential`。 |
| [labels.csv](labels.csv) | `11,779` | 一行代表一条“小区代表点 → 官方归属学校”关系。同一点位的多行共同组成其归属学校集合。 |
