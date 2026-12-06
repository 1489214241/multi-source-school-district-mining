# 杭州市四区公开标准总表（`data/hangzhou/tabular_catalog/`）

本目录与顶层 [../../tabular_catalog/](../../tabular_catalog/README.md) 字段结构 100% 同构，保存**杭州市四个行政区（拱墅区、萧山区、富阳区、临安区）**的全部公开输入标准 CSV 表。配套标准答案存放在 [../../gold/hangzhou/tabular_labels/](../../gold/hangzhou/tabular_labels/README.md)。

| 文件 | 行数 | 说明 | 主键 |
|---|---:|---|---|
| [sites.csv](sites.csv) | `3,659` | 待判小区坐标组代表点（拱墅 `1,261`、萧山 `1,204`、临安 `757`、富阳 `437`）。 | `district + site_id` |
| [schools.csv](schools.csv) | `240` | 公办小学或校区目录。 | `district + school_id` |
| [policy.csv](policy.csv) | `240` | 2026 年公开招生划片范围文本与来源链接。 | `district + school_id + entry` |
