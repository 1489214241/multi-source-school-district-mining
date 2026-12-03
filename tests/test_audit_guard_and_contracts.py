"""Contract tests for `audit_guard`, `registry.json`, checkpoint presence, and tabular catalog counts."""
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
    assert len(reg["views"]) == 3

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
    assert ckpt_count == 36

    cat_dir = root / "data" / "tabular_catalog"
    expected_rows = {"sites.csv": 9637, "schools.csv": 772, "policy.csv": 1122}
    for fn, exp_n in expected_rows.items():
        with (cat_dir / fn).open(encoding="utf-8-sig", newline="") as f:
            n = sum(1 for _ in csv.DictReader(f))
        assert n == exp_n, f"{fn}: expected {exp_n} rows, got {n}"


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
set_guard_stage("fit_source", "龙华区", sup_dir, allowed_sources=["龙岗区", "光明区", "坪山"], allow_supervision=True)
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
