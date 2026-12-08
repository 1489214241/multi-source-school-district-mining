"""Contract tests for `audit_guard`, `registry.json`, checkpoint presence, and tabular catalog counts.

Final scope: pure two-city Shenzhen + Changsha cohort (8 districts, 5,978 public sites, 532 schools,
882 policy rows, 24 sealed `.ubj` PACE-Zone Pure Single-Tree boosters, 5,807 scored Gold groups).
"""
from __future__ import annotations

import csv
import subprocess
import sys

from multisource_zoning.audit_guard import REPO_ROOT, load_registry, resolve_repo_root


def test_registry_checkpoints_and_catalog_contracts() -> None:
    root = resolve_repo_root()
    assert root == REPO_ROOT
    assert (root / "data").is_dir()
    assert (root / "checkpoints").is_dir()

    reg = load_registry()
    assert [v["city_key"] for v in reg["views"]] == ["shenzhen", "changsha"]
    assert sum(int(v["expected_scored_groups"]) for v in reg["views"]) == 5807
    assert {v["city_key"]: int(v["expected_scored_groups"]) for v in reg["views"]} == {
        "shenzhen": 2045,
        "changsha": 3762,
    }
    assert sum(int(v["expected_stage1_rows"]) for v in reg["views"]) == 5978
    assert "hangzhou" not in (REPO_ROOT / "src" / "multisource_zoning" / "registry.json").read_text(encoding="utf-8")

    ckpt_count = 0
    for vcfg in reg["views"]:
        comp_dir = root / vcfg["compiled_dir"]
        sup_dir = root / vcfg["source_supervision_dir"]
        ckpt_dir = root / vcfg["checkpoints_dir"]
        assert len(vcfg["districts"]) == 4
        for d in vcfg["districts"]:
            assert (comp_dir / f"{d}_pack.pkl.gz").is_file()
            assert (comp_dir / f"{d}_neural.npz").is_file()
            assert (sup_dir / f"{d}.npz").is_file()
            for seed in reg["seeds"]:
                assert (ckpt_dir / d / f"set_tabm_seed{seed}.pt").is_file()
                ckpt_count += 1
    assert ckpt_count == 24  # 2 views x 4 districts x 3 seeds (legacy SetTabM baseline weights)

    # 24 = 2 views x 4 districts x 1 branch (`sync_geo`) x 3 seeds sealed PACE-Zone single-tree boosters
    pace_root = root / reg["pace_checkpoints_dir"]
    ubj = sorted(pace_root.rglob("*.ubj"))
    assert len(ubj) == 24, f"expected 24 sealed .ubj boosters, got {len(ubj)}"
    assert not any("sync_ref" in p.name or "af_geo" in p.name for p in ubj), (
        "Pure Single-Tree checkpoints must contain only `sync_geo` boosters (0 sync_ref, 0 af_geo)"
    )
    assert not (root / "checkpoints" / "hangzhou").exists()
    assert not (pace_root / "hangzhou_pure_policy").exists()

    cat_dir = root / "data" / "tabular_catalog"
    expected_rows = {"sites.csv": 5978, "schools.csv": 532, "policy.csv": 882}
    for fn, exp_n in expected_rows.items():
        with (cat_dir / fn).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == exp_n, f"{fn}: expected {exp_n} rows, got {len(rows)}"
        if "city" in rows[0]:
            assert {r["city"] for r in rows} <= {"深圳", "长沙", "shenzhen", "changsha", "深圳市", "长沙市"}

    lbl_dir = root / "data" / "gold" / "tabular_labels"
    expected_lbl_rows = {"label_status.csv": 5978, "labels.csv": 8881}
    for fn, exp_n in expected_lbl_rows.items():
        with (lbl_dir / fn).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == exp_n, f"{fn}: expected {exp_n} rows, got {len(rows)}"


def test_blind_audit_hook_blocks_gold_and_target_supervision(tmp_path) -> None:
    probe_code = """
import pathlib, sys
from multisource_zoning.audit_guard import REPO_ROOT, install_blind_audit_hook, set_guard_stage

w_root = pathlib.Path(sys.argv[1])
install_blind_audit_hook(write_root=w_root)

# 1. Gold directory must be blocked
try:
    open(REPO_ROOT / "data/gold/tabular_labels/labels.csv", "r", encoding="utf-8")
    raise SystemExit("FAIL_GOLD_ALLOWED")
except PermissionError:
    pass

# 2. External .geojson anywhere must be blocked
try:
    open(w_root / "leak.geojson", "r", encoding="utf-8")
    raise SystemExit("FAIL_GEOJSON_ALLOWED")
except PermissionError:
    pass

# 3. Held-out target supervision must be blocked even in fit_source
sup_dir = REPO_ROOT / "data/shenzhen/source_supervision"
set_guard_stage("fit_source", "龙华区", sup_dir, allowed_sources=["龙岗区", "光明区", "坪山区"], allow_supervision=True)
try:
    open(sup_dir / "龙华区.npz", "rb")
    raise SystemExit("FAIL_TARGET_SUP_ALLOWED")
except PermissionError:
    pass

# 4. Allowed source supervision must succeed in fit_source, then fail in infer_target
with open(sup_dir / "龙岗区.npz", "rb") as f:
    assert len(f.read(16)) == 16

set_guard_stage("infer_target", "龙华区", None, allow_supervision=False)
try:
    open(sup_dir / "龙岗区.npz", "rb")
    raise SystemExit("FAIL_INFER_SUP_ALLOWED")
except PermissionError:
    pass

# 5. Writing outside write_root must be blocked
try:
    open(REPO_ROOT / "outputs/illegal_write.txt", "w", encoding="utf-8")
    raise SystemExit("FAIL_WRITE_ALLOWED")
except PermissionError:
    pass

print("AUDIT_HOOK_ALL_CHECKS_PASSED")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", probe_code, str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "AUDIT_HOOK_ALL_CHECKS_PASSED" in proc.stdout


def test_strict_whitelist_blocks_outputs_backups_and_target_npz(tmp_path) -> None:
    """Special test (2): the runtime input whitelist rejects historical `outputs/` backups, renamed
    supervision copies, diagnosis ledgers and the held-out target `.npz`, while public inputs pass."""
    probe_code = r"""
import pathlib, sys
from multisource_zoning.audit_guard import (
    REPO_ROOT, install_blind_audit_hook, set_audit_stage, get_opened_supervision_by_fold,
)

w_root = pathlib.Path(sys.argv[1])
install_blind_audit_hook(write_root=w_root)
failures = []

def must_block(p, mode="rb"):
    p = pathlib.Path(p)
    if not p.exists():
        return  # only probe files that exist in this checkout
    try:
        with open(p, mode):
            pass
        failures.append(f"ALLOWED:{p.relative_to(REPO_ROOT).as_posix()}")
    except PermissionError:
        pass

def must_allow(p, mode="rb"):
    try:
        with open(p, mode) as f:
            f.read(8)
    except PermissionError as e:
        failures.append(f"BLOCKED:{p}:{e}")

out = REPO_ROOT / "outputs"
probe_globs = [
    "v1_frozen_backup_shenzhen_20261202/data_shenzhen_source_supervision/*.npz",
    "v1_frozen_backup_shenzhen_20261202/outputs_verification/*",
    "v1_frozen_backup_shenzhen_20261202/checkpoints_shenzhen/*/fold_meta.json",
    "sparse_ref_study_20261202/**/*.json",
    "深圳Gold去防御修复_20261202/**/*",
    "非住宅清理备份_20261202/**/*",
    "conversation_visuals/**/*",
    "stage1_blind/**/*.json",
]
n_probed = 0
for g in probe_globs:
    for p in sorted(out.glob(g))[:6]:
        if p.is_file():
            n_probed += 1
            must_block(p)
if n_probed == 0:
    failures.append("NO_OUTPUTS_BACKUP_FILES_PROBED")

for p in sorted((REPO_ROOT / ".local-only").glob("*/**/*.npz"))[:4]:
    must_block(p)
must_block(REPO_ROOT / "docs" / "evidence_ledgers" / "README.md")
must_block(REPO_ROOT / "data" / "gold" / "changsha" / "changsha_complete_gold.json")

# Public inputs on the static whitelist must remain readable
must_allow(REPO_ROOT / "data" / "tabular_catalog" / "sites.csv")
must_allow(REPO_ROOT / "data" / "shenzhen" / "compiled_v13" / "龙华区_pack.pkl.gz")

# Per-fold isolation: train_source on 雨花区 may read sibling sources but never 雨花区.npz
sup = REPO_ROOT / "data" / "changsha" / "source_supervision"
set_audit_stage("train_source", target="雨花区")
must_block(sup / "雨花区.npz")
must_block(REPO_ROOT / "data" / "shenzhen" / "source_supervision" / "龙华区.npz")  # cross-city
must_allow(sup / "天心区.npz")
set_audit_stage("infer_target", target="雨花区")
must_block(sup / "天心区.npz")

fold_map = get_opened_supervision_by_fold()
for fk, files in fold_map.items():
    tgt = fk.split("/")[-1].split("::")[-1]
    if any(pathlib.PurePosixPath(f).stem == tgt for f in files):
        failures.append(f"TARGET_LEAK_IN_FOLD:{fk}")
if not any(f.endswith("天心区.npz") for files in fold_map.values() for f in files):
    failures.append("FOLD_AUDIT_MISSING")

print("FAILURES=" + "|".join(failures))
print(f"PROBED={n_probed}")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", probe_code, str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "FAILURES=\n" in proc.stdout or proc.stdout.strip().splitlines()[0] == "FAILURES=", proc.stdout
