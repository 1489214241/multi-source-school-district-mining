"""Runtime Anti-Leakage & Gold-Blindness Audit Guard (`audit_guard.py`).

Enforces strict Stage-1 Gold-blindness via `sys.addaudithook`:
1. Blocks ALL opens of `data/gold/`, `outputs/verification/`, `.geojson`, and any Gold/scored files.
2. Restricts `source_supervision/<district>.npz` strictly to `stage == "fit_source"` where
   `district != target` and `district in allowed_sources`.
3. Restricts file writes during Stage-1 strictly to `outputs/stage1_blind/` (or custom `write_root`).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent


def resolve_repo_root() -> Path:
    """Resolve the workspace root containing `data/` & `checkpoints/` under editable or standard installs."""
    env_root = os.environ.get("MULTISOURCE_ZONING_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    src_parent = PACKAGE_DIR.parents[1]
    if (src_parent / "data").is_dir() or (src_parent / "checkpoints").is_dir():
        return src_parent
    cwd = Path.cwd().resolve()
    for cand in (cwd, *cwd.parents):
        if (cand / "data").is_dir() and ((cand / "checkpoints").is_dir() or (cand / "pyproject.toml").is_file()):
            return cand
    return src_parent


REPO_ROOT = resolve_repo_root()


def load_registry() -> dict[str, Any]:
    """Load `registry.json` bundled inside `multisource_zoning`."""
    return read_json(PACKAGE_DIR / "registry.json")


_GUARD_STATE: dict[str, Any] = {
    "installed": False,
    "stage": "init",
    "target": None,
    "active_view": "init",
    "allowed_sup_dir": None,
    "allowed_sources": frozenset(),
    "allow_supervision": False,
    "write_root": (REPO_ROOT / "outputs" / "stage1_blind").resolve(),
    "blocked_external_roots": (),
    "opened_files": set(),
    "opened_by_view": {},
}

_FORBIDDEN_PARTS = frozenset({
    "gold",
    "verification",
    "评价数据",
    "实验结果",
})

_GLOBAL_FORBIDDEN_LEAF_PARTS = frozenset({
    "gold",
    "评价数据",
    "实验结果",
})

_FORBIDDEN_SUBSTRINGS = (
    "polygons.json",
    "point_gold.json",
    "source_labels",
    "labels.csv",
    "label_status.csv",
    "official_scope",
    "官方学区范围",
    "小区_学校gold",
    "complete_gold",
    "master_v13_ledger",
)


def set_guard_stage(
    stage: str,
    target: str | None,
    allowed_sup_dir: Path | None,
    *,
    allowed_sources: list[str] | tuple[str, ...] | set[str] = (),
    allow_supervision: bool = False,
    active_view: str | None = None,
) -> None:
    _GUARD_STATE["stage"] = str(stage)
    _GUARD_STATE["target"] = str(target) if target is not None else None
    _GUARD_STATE["allowed_sup_dir"] = Path(allowed_sup_dir).resolve() if allowed_sup_dir is not None else None
    _GUARD_STATE["allowed_sources"] = frozenset(str(x) for x in allowed_sources)
    _GUARD_STATE["allow_supervision"] = bool(allow_supervision)
    if active_view is not None:
        _GUARD_STATE["active_view"] = str(active_view)


def install_blind_audit_hook(
    *,
    write_root: Path | None = None,
    blocked_external_roots: tuple[Path, ...] = (),
) -> None:
    if write_root is not None:
        _GUARD_STATE["write_root"] = Path(write_root).resolve()
    env_blocked = tuple(
        Path(p.strip()).expanduser().resolve()
        for p in os.environ.get("MULTISOURCE_BLOCKED_ROOTS", "").split(os.pathsep)
        if p.strip()
    )
    if blocked_external_roots or env_blocked:
        _GUARD_STATE["blocked_external_roots"] = tuple(
            dict.fromkeys([*(Path(p).resolve() for p in blocked_external_roots), *env_blocked])
        )
    if _GUARD_STATE["installed"]:
        return

    def _hook(event: str, args: tuple) -> None:
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            path = Path(os.fsdecode(args[0])).resolve()
        except Exception:
            return

        for ext_r in _GUARD_STATE["blocked_external_roots"]:
            if path.is_relative_to(ext_r):
                raise PermissionError(f"External workspace access strictly blocked: {path}")

        name_low = path.name.lower()
        tail_parts_low = {p.lower() for p in path.parts[-4:]}
        path_posix_low = path.as_posix().lower()

        if not path.is_relative_to(REPO_ROOT):
            if (
                (tail_parts_low & _GLOBAL_FORBIDDEN_LEAF_PARTS)
                or name_low.endswith(".geojson")
                or any(tok in path_posix_low for tok in _FORBIDDEN_SUBSTRINGS)
            ):
                raise PermissionError(f"Gold-blind audit hook blocked external forbidden file: {path}")
            return

        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        w_root = _GUARD_STATE["write_root"]
        if any(ch in mode for ch in ("w", "a", "+", "x")) and not path.is_relative_to(w_root):
            raise PermissionError(f"Stage-1 write outside {w_root} strictly forbidden: {path} (mode={mode})")

        rel = path.relative_to(REPO_ROOT).as_posix()
        rel_parts_low = {p.lower() for p in Path(rel).parts}
        rel_low = rel.lower()

        if "source_supervision" in rel_parts_low or name_low == "answers.json":
            st = _GUARD_STATE["stage"]
            tgt = _GUARD_STATE["target"]
            sup_dir = _GUARD_STATE["allowed_sup_dir"]
            allowed_srcs = _GUARD_STATE["allowed_sources"]
            if not _GUARD_STATE["allow_supervision"] or st != "fit_source":
                raise PermissionError(f"Source supervision blocked outside fit_source (stage={st}): {path}")
            if not tgt:
                raise PermissionError(f"Source supervision requires active held-out target: {path}")
            dist_owner = path.parent.name if name_low == "answers.json" else path.stem
            if dist_owner == tgt:
                raise PermissionError(f"Held-out target supervision strictly blocked ({tgt}): {path}")
            if allowed_srcs and dist_owner not in allowed_srcs:
                raise PermissionError(f"District {dist_owner} not in active 3-source set: {path}")
            if sup_dir is None or not path.is_relative_to(sup_dir):
                raise PermissionError(f"Cross-city supervision access blocked: {path}")
            _GUARD_STATE["opened_files"].add(rel)
            vw = str(_GUARD_STATE.get("active_view") or "init")
            _GUARD_STATE["opened_by_view"].setdefault(vw, set()).add(rel)
            return

        if (
            (rel_parts_low & _FORBIDDEN_PARTS)
            or name_low.endswith(".geojson")
            or any(tok in rel_low for tok in _FORBIDDEN_SUBSTRINGS)
        ):
            raise PermissionError(f"Gold-blind audit hook blocked forbidden file: {path}")

        _GUARD_STATE["opened_files"].add(rel)
        vw = str(_GUARD_STATE.get("active_view") or "init")
        _GUARD_STATE["opened_by_view"].setdefault(vw, set()).add(rel)

    sys.addaudithook(_hook)
    _GUARD_STATE["installed"] = True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
