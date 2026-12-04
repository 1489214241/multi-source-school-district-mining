# 两城八区官方归属真值标准表（`gold/tabular_labels/`）

本目录与公开输入总表 [../../tabular_catalog/](../../tabular_catalog/README.md) 一一对应，保存深圳、长沙两城八区的官方学区归属标准答案（共锁死 **`5,807` 个评测组** = 深圳 `2,045` 组 + 长沙 `3,762` 组）。Stage-1 盲态运行期间由 `audit_guard.py` 全程禁止读取，仅用于 Stage-2 评测与核验。字段与 SHA-256 校验见 [datapackage.json](datapackage.json)。

## 表结构说明

| 文件 | 行数 | 含义与状态说明 |
|---|---:|---|
| [label_status.csv](label_status.csv) | `5,978` | 每行对应 [sites.csv](../../tabular_catalog/sites.csv) 中的一个待判小区代表点。`mapped` 共 `5,909` 行（深圳 `2,045` 行对应 `2,045` 组；长沙 `3,864` 行对应 `3,762` 组，合计 **`5,807` 组**）；其余 `62` 个标为 `missing`（长沙跨区/超范围未纳入点位），`5` 个标为 `unmapped`，`2` 个标为 `non_residential`（深圳龙岗非住宅点位）。 |
| [labels.csv](labels.csv) | `8,881` | 一行代表一条“已映射小区代表点 → 官方归属学校”正例关系（深圳 `5,004` 条，长沙 `3,877` 条），与 [../shenzhen/source_labels/](../shenzhen/source_labels) 及 [../changsha/changsha_complete_gold.json](../changsha/changsha_complete_gold.json) 100% 零差异对齐。同一点位的多行共同组成其官方对口学校集合。 |
