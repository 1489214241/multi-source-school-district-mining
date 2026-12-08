"""Runtime Anti-Leakage & Strict Input-Whitelist Audit Guard (`audit_guard.py`).

Enforces strict Stage-1 Gold-blindness and fold-level supervision isolation via `sys.addaudithook`:
1. Strict workspace input whitelist: permits reading ONLY from `src/`, `scripts/`, `pyproject.toml`,
   `data/tabular_catalog/`, `data/{city}/raw/`, `data/{city}/compiled_v13/`, the active checkpoint
   directory (`CKPT_ROOT`), the active Stage-1 output directory (`STAGE1_OUT`), and (ONLY when
   `stage in {"fit_source", "train_source"}` and `src_district != current_target`)
   `data/{city}/source_supervision/{src_district}.npz`.
2. Blocks ALL reads of `data/gold/`, `docs/evidence_ledgers/`, `.local-only/` (unless explicitly
   designated as temporary `STAGE1_OUT` / `CKPT_ROOT`), historical/backup/diagnosis folders under
   `outputs/`, `.geojson` files, and held-out target supervision `{target}.npz`.
3. Records fold-scoped supervision accesses in `opened_supervision_by_fold` for independent Gate-A
   post-hoc verification.
4. Restricts file writes during Stage-1 strictly to `write_root` (`STAGE1_OUT`) and validated
   `extra_write_roots`.
"""
from __future__ import annotations

import collections.abc
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable, Iterator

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


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_registry() -> dict[str, Any]:
    """Load `registry.json` bundled inside `multisource_zoning`."""
    return read_json(PACKAGE_DIR / "registry.json")


def _load_registry_topology() -> tuple[frozenset[str], dict[str, tuple[str, str, tuple[str, ...]]]]:
    """Pre-load registered cities and district -> (city_key, view_id, all_districts) mapping."""
    try:
        reg = json.loads((PACKAGE_DIR / "registry.json").read_text(encoding="utf-8-sig"))
    except Exception:
        return frozenset({"shenzhen", "changsha", "hangzhou"}), {}
    cities: set[str] = set()
    dist_map: dict[str, tuple[str, str, tuple[str, ...]]] = {}
    for v in reg.get("views", ()):
        ck = str(v["city_key"])
        vid = str(v["view_id"])
        ds = tuple(str(d) for d in v.get("districts", ()))
        cities.add(ck)
        for d in ds:
            dist_map[d] = (ck, vid, ds)
    if "hangzhou" not in cities and (REPO_ROOT / "data" / "hangzhou" / "raw").is_dir():
        hz_ds = ("拱墅区", "萧山区", "富阳区", "临安区")
        cities.add("hangzhou")
        for d in hz_ds:
            dist_map.setdefault(d, ("hangzhou", "hangzhou_pure_policy", hz_ds))
    return frozenset(cities), dist_map


_ALLOWED_CITIES, _DISTRICT_TOPOLOGY = _load_registry_topology()

class _AppendOnlyAuditSet(set):
    """Append-only set for audit logs that forbids silent erasure or tampering."""

    def _forbid(self, *_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError("Audit trail is append-only; clearing or removing recorded entries is forbidden")

    clear = _forbid
    remove = _forbid
    discard = _forbid
    pop = _forbid
    difference_update = _forbid
    intersection_update = _forbid
    symmetric_difference_update = _forbid
    __isub__ = _forbid
    __iand__ = _forbid
    __ixor__ = _forbid


class _AppendOnlyAuditMap(dict):
    """Append-only mapping of `key -> _AppendOnlyAuditSet` for view/fold audit trails."""

    def _forbid(self, *_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError("Audit trail map is append-only; deleting or overwriting recorded keys is forbidden")

    def setdefault(self, key: Any, default: Any = None) -> _AppendOnlyAuditSet:
        if key in self:
            return dict.__getitem__(self, key)
        bucket = _AppendOnlyAuditSet(default or ())
        dict.__setitem__(self, key, bucket)
        return bucket

    __setitem__ = _forbid
    __delitem__ = _forbid
    clear = _forbid
    pop = _forbid
    popitem = _forbid
    update = _forbid


class _ProtectedGuardState(collections.abc.Mapping):
    """Read-only public view of `_RAW_GUARD_STATE` preventing direct external state tampering."""

    def __init__(self, backing: dict[str, Any]) -> None:
        self._backing = backing

    def __getitem__(self, key: str) -> Any:
        return self._backing[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._backing)

    def __len__(self) -> int:
        return len(self._backing)

    def __contains__(self, key: object) -> bool:
        return key in self._backing

    def __repr__(self) -> str:
        return repr(self._backing)

    def _forbid(self, *_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError(
            "Direct mutation of `_GUARD_STATE` is forbidden; use `set_guard_stage` / `set_audit_stage` / `install_blind_audit_hook`"
        )

    __setitem__ = _forbid
    __delitem__ = _forbid
    clear = _forbid
    pop = _forbid
    popitem = _forbid
    update = _forbid
    setdefault = _forbid


_RAW_GUARD_STATE: dict[str, Any] = {
    "installed": False,
    "stage": "init",
    "target": None,
    "active_view": "init",
    "allowed_sup_dir": None,
    "allowed_sources": frozenset(),
    "allow_supervision": False,
    "write_root": (REPO_ROOT / "outputs" / "stage1_blind").resolve(),
    "extra_write_roots": (),
    "ckpt_root": None,
    "blocked_external_roots": (),
    "opened_files": _AppendOnlyAuditSet(),
    "opened_by_view": _AppendOnlyAuditMap(),
    "opened_supervision_by_fold": _AppendOnlyAuditMap(),
}

_GUARD_STATE: collections.abc.Mapping[str, Any] = _ProtectedGuardState(_RAW_GUARD_STATE)

_FORBIDDEN_PARTS = frozenset({
    "gold",
    "verification",
    "evidence_ledgers",
    "评价数据",
    "实验结果",
})

_GLOBAL_FORBIDDEN_LEAF_PARTS = frozenset({
    "gold",
    "评价数据",
    "实验结果",
})

_FORBIDDEN_EXACT_NAMES = frozenset({
    "labels.csv",
    "label_status.csv",
    "source_labels_sha256.json",
    "changsha_complete_gold.json",
    "官方学区范围.json",
    "小区_学校gold.json",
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
    "dropin_gold",
    "过度防御",
)


def _validate_configured_root(p: Path, label: str) -> Path:
    rp = Path(p).expanduser().resolve()
    broad_forbidden = {
        REPO_ROOT,
        (REPO_ROOT / "data").resolve(),
        (REPO_ROOT / "src").resolve(),
        (REPO_ROOT / "scripts").resolve(),
        (REPO_ROOT / "docs").resolve(),
        (REPO_ROOT / "outputs").resolve(),
        (REPO_ROOT / ".local-only").resolve(),
    }
    if rp in broad_forbidden:
        raise PermissionError(f"Unsafe {label} points to broad workspace directory: {rp}")
    gold_root = (REPO_ROOT / "data" / "gold").resolve()
    ledgers_root = (REPO_ROOT / "docs" / "evidence_ledgers").resolve()
    if rp.is_relative_to(gold_root) or rp.is_relative_to(ledgers_root):
        raise PermissionError(f"Forbidden {label} inside Gold or evidence ledgers: {rp}")
    return rp


def set_guard_stage(
    stage: str,
    target: str | None,
    allowed_sup_dir: Path | None,
    *,
    allowed_sources: Iterable[str] = (),
    allow_supervision: bool = False,
    active_view: str | None = None,
) -> None:
    st_raw = str(stage)
    # Normalize "train_source" -> "fit_source" so downstream `stage != "fit_source"` assertions hold
    st_norm = "fit_source" if st_raw == "train_source" else st_raw
    _RAW_GUARD_STATE["stage"] = st_norm
    _RAW_GUARD_STATE["target"] = str(target) if target is not None else None
    if st_norm == "fit_source":
        _RAW_GUARD_STATE["allowed_sup_dir"] = Path(allowed_sup_dir).resolve() if allowed_sup_dir is not None else None
        _RAW_GUARD_STATE["allowed_sources"] = frozenset(str(x) for x in allowed_sources)
        _RAW_GUARD_STATE["allow_supervision"] = bool(allow_supervision)
    else:
        _RAW_GUARD_STATE["allowed_sup_dir"] = None
        _RAW_GUARD_STATE["allowed_sources"] = frozenset()
        _RAW_GUARD_STATE["allow_supervision"] = False
    if active_view is not None:
        _RAW_GUARD_STATE["active_view"] = str(active_view)


def set_audit_stage(
    stage: str,
    target: str | None = None,
    allowed_sup_dir: Path | None = None,
    *,
    allowed_sources: Iterable[str] = (),
    allow_supervision: bool | None = None,
    active_view: str | None = None,
) -> None:
    """Ergonomic stage switcher supporting `train_source` (`fit_source`) and `infer_target`."""
    st_raw = str(stage)
    is_train = st_raw in {"train_source", "fit_source"}
    srcs = list(allowed_sources)
    sup_dir = allowed_sup_dir
    vw = active_view
    if is_train and target is not None and target in _DISTRICT_TOPOLOGY:
        ck, vid, ds_all = _DISTRICT_TOPOLOGY[target]
        if sup_dir is None:
            sup_dir = REPO_ROOT / "data" / ck / "source_supervision"
        if not srcs:
            srcs = [d for d in ds_all if d != target]
        if vw is None:
            vw = vid
    set_guard_stage(
        "fit_source" if is_train else st_raw,
        target,
        sup_dir,
        allowed_sources=srcs,
        allow_supervision=(is_train if allow_supervision is None else bool(allow_supervision)),
        active_view=vw,
    )


def get_opened_supervision_by_fold() -> dict[str, list[str]]:
    """Return deterministic per-fold supervision file audit mapping (`fold_key -> sorted rel paths`)."""
    raw: dict[str, set[str]] = _RAW_GUARD_STATE["opened_supervision_by_fold"]
    return {k: sorted(v) for k, v in sorted(raw.items())}


def _fold_audit_key(rel_parts: tuple[str, ...], target: str) -> str:
    vw = str(_RAW_GUARD_STATE.get("active_view") or "")
    if vw and vw not in {"init", "setup", "catalog", "public_inputs", "seal"}:
        if vw.endswith(f"/{target}") or vw.endswith(f"::{target}"):
            return vw
        return f"{vw}/{target}"
    city_part = rel_parts[1] if len(rel_parts) >= 2 else "unknown"
    return f"{city_part}/{target}"


def install_blind_audit_hook(
    *,
    write_root: Path | None = None,
    extra_write_roots: tuple[Path, ...] = (),
    ckpt_root: Path | None = None,
    blocked_external_roots: tuple[Path, ...] = (),
) -> None:
    sys.dont_write_bytecode = True
    if write_root is not None:
        _RAW_GUARD_STATE["write_root"] = _validate_configured_root(write_root, "write_root")
    _RAW_GUARD_STATE["extra_write_roots"] = tuple(
        _validate_configured_root(p, "extra_write_root") for p in extra_write_roots
    )
    if ckpt_root is not None:
        _RAW_GUARD_STATE["ckpt_root"] = _validate_configured_root(ckpt_root, "ckpt_root")
    env_blocked = tuple(
        Path(p.strip()).expanduser().resolve()
        for p in os.environ.get("MULTISOURCE_BLOCKED_ROOTS", "").split(os.pathsep)
        if p.strip()
    )
    if blocked_external_roots or env_blocked:
        _RAW_GUARD_STATE["blocked_external_roots"] = tuple(
            dict.fromkeys([*(Path(p).resolve() for p in blocked_external_roots), *env_blocked])
        )
    if _RAW_GUARD_STATE["installed"]:
        return

    def _hook(event: str, args: tuple) -> None:
        if event == "os.scandir" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            try:
                sp = Path(os.fsdecode(args[0])).resolve()
            except Exception:
                return
            if sp.is_relative_to(REPO_ROOT):
                s_parts_low = {p.lower() for p in sp.relative_to(REPO_ROOT).parts}
                if s_parts_low & _FORBIDDEN_PARTS:
                    raise PermissionError(f"Audit guard blocked directory scan of forbidden path: {sp}")
            return

        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        try:
            raw_arg_str = os.fsdecode(args[0])
            if raw_arg_str.strip().lower() in {"nul", "/dev/null", "\\\\.\\nul"}:
                return
            path = Path(raw_arg_str).resolve()
        except Exception:
            return
        if path.name.lower() == "nul" and str(path).startswith("\\\\.\\"):
            return

        for ext_r in _RAW_GUARD_STATE["blocked_external_roots"]:
            if path.is_relative_to(ext_r):
                raise PermissionError(f"External workspace access strictly blocked: {path}")

        name_low = path.name.lower()
        tail_parts_low = {p.lower() for p in path.parts[-4:]}
        path_posix_low = path.as_posix().lower()
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        is_write = any(ch in mode for ch in ("w", "a", "+", "x"))
        w_root: Path = _RAW_GUARD_STATE["write_root"]
        extra_w: tuple[Path, ...] = _RAW_GUARD_STATE.get("extra_write_roots", ())
        ckpt_root: Path | None = _RAW_GUARD_STATE.get("ckpt_root")
        in_authorized_write = path.is_relative_to(w_root) or any(path.is_relative_to(er) for er in extra_w)

        if not path.is_relative_to(REPO_ROOT):
            if (
                (tail_parts_low & _GLOBAL_FORBIDDEN_LEAF_PARTS)
                or name_low in _FORBIDDEN_EXACT_NAMES
                or name_low.endswith(".geojson")
                or "source_supervision" in path_posix_low
                or name_low == "answers.json"
                or any(tok in path_posix_low for tok in _FORBIDDEN_SUBSTRINGS)
            ):
                raise PermissionError(f"Gold-blind audit hook blocked external forbidden file: {path}")
            if is_write and not in_authorized_write:
                raise PermissionError(
                    f"Stage-1 external write outside authorized write_root ({w_root}) strictly forbidden: {path} (mode={mode})"
                )
            in_authorized_ckpt = ckpt_root is not None and path.is_relative_to(ckpt_root)
            if in_authorized_write or in_authorized_ckpt:
                ext_rel = path.as_posix()
                _RAW_GUARD_STATE["opened_files"].add(ext_rel)
                vw_ext = str(_RAW_GUARD_STATE.get("active_view") or "init")
                _RAW_GUARD_STATE["opened_by_view"].setdefault(vw_ext).add(ext_rel)
            return

        rel_path_obj = path.relative_to(REPO_ROOT)
        rel = rel_path_obj.as_posix()
        parts = rel_path_obj.parts
        rel_parts_low = {p.lower() for p in parts}
        rel_low = rel.lower()

        # 1. Unconditional ban on Gold / verification / geojson / scored artifacts anywhere in REPO_ROOT
        if (
            (rel_parts_low & _FORBIDDEN_PARTS)
            or name_low in _FORBIDDEN_EXACT_NAMES
            or name_low.endswith(".geojson")
            or any(tok in rel_low for tok in _FORBIDDEN_SUBSTRINGS)
        ):
            raise PermissionError(f"Gold-blind audit hook blocked forbidden file: {path}")

        # 2. Strict write containment
        if is_write and not in_authorized_write:
            raise PermissionError(f"Stage-1 write outside {w_root} strictly forbidden: {path} (mode={mode})")

        # 3. Source supervision isolation (blocks ALL backup/renamed supervision folders under outputs/ or .local-only/)
        if "source_supervision" in rel_low or name_low == "answers.json":
            is_canonical_sup = (
                len(parts) == 4
                and parts[0] == "data"
                and parts[1] in _ALLOWED_CITIES
                and parts[2] == "source_supervision"
                and path.suffix.lower() == ".npz"
            ) or (
                name_low == "answers.json"
                and _RAW_GUARD_STATE["allowed_sup_dir"] is not None
                and path.is_relative_to(_RAW_GUARD_STATE["allowed_sup_dir"])
            )
            if not is_canonical_sup:
                raise PermissionError(f"Non-canonical or backup supervision file strictly blocked: {path}")

            st = _RAW_GUARD_STATE["stage"]
            tgt = _RAW_GUARD_STATE["target"]
            sup_dir = _RAW_GUARD_STATE["allowed_sup_dir"]
            allowed_srcs = _RAW_GUARD_STATE["allowed_sources"]
            if not _RAW_GUARD_STATE["allow_supervision"] or st not in {"fit_source", "train_source"}:
                raise PermissionError(f"Source supervision blocked outside train_source/fit_source (stage={st}): {path}")
            if not tgt:
                raise PermissionError(f"Source supervision requires active held-out target: {path}")
            dist_owner = path.parent.name if name_low == "answers.json" else path.stem
            if dist_owner == tgt:
                raise PermissionError(f"Held-out target supervision strictly blocked ({tgt}): {path}")
            if allowed_srcs and dist_owner not in allowed_srcs:
                raise PermissionError(f"District {dist_owner} not in active source set: {path}")
            if sup_dir is None or not path.is_relative_to(sup_dir):
                raise PermissionError(f"Cross-city supervision access blocked: {path}")

            _RAW_GUARD_STATE["opened_files"].add(rel)
            vw = str(_RAW_GUARD_STATE.get("active_view") or "init")
            _RAW_GUARD_STATE["opened_by_view"].setdefault(vw).add(rel)
            fk = _fold_audit_key(parts, tgt)
            _RAW_GUARD_STATE["opened_supervision_by_fold"].setdefault(fk).add(rel)
            return

        # 4. Strict workspace input whitelist
        in_active_stage1_or_write = in_authorized_write
        if ckpt_root is not None:
            in_active_ckpt = path.is_relative_to(ckpt_root)
        else:
            in_active_ckpt = (
                len(parts) >= 2
                and parts[0] == "checkpoints"
                and parts[1] in (_ALLOWED_CITIES | {"pace_zone", "mgeo_paper"})
            )
        in_static_whitelist = (
            rel == "pyproject.toml"
            or (len(parts) >= 1 and parts[0] in {"src", "scripts"})
            or (len(parts) >= 2 and parts[0] == "data" and parts[1] == "tabular_catalog")
            or (
                len(parts) >= 3
                and parts[0] == "data"
                and parts[1] in _ALLOWED_CITIES
                and parts[2] in {"raw", "compiled_v13", "tabular_catalog"}
            )
        )
        if not (in_active_stage1_or_write or in_active_ckpt or in_static_whitelist):
            raise PermissionError(
                f"Strict input whitelist blocked unauthorized workspace file (stage={_RAW_GUARD_STATE['stage']}): {path}"
            )

        _RAW_GUARD_STATE["opened_files"].add(rel)
        vw = str(_RAW_GUARD_STATE.get("active_view") or "init")
        _RAW_GUARD_STATE["opened_by_view"].setdefault(vw).add(rel)

    sys.addaudithook(_hook)
    _RAW_GUARD_STATE["installed"] = True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
