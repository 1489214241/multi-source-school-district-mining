"""Materialize public MGeo inputs for each city in the active registry."""
import gzip
import json
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
from multisource_zoning.audit_guard import _GUARD_STATE, install_blind_audit_hook, load_registry, set_guard_stage, sha256_file
from multisource_zoning.mgeo_inputs import load_city_inputs
from transformers import BertTokenizerFast

STUDY = Path(os.environ.get("MGEO_STUDY_DIR", ROOT / "outputs/mgeo_sz_cs_training")).resolve()
STAGE = STUDY / "stage1_blind"
ASSETS = ROOT / "checkpoints/mgeo_paper"


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def packs_for(city):
    result = {}
    for path in sorted((ROOT / "data" / city / "compiled_v13").glob("*_pack.pkl.gz")):
        with gzip.open(path, "rb") as inp:
            pack = pickle.load(inp)["u_hard_g1"]
        result[pack["district"]] = pack
    if len(result) != 4:
        raise ValueError(f"Expected four districts for {city}")
    return result


def main():
    out = STAGE / "public_inputs"
    out.mkdir(parents=True, exist_ok=True)
    if (STAGE / "seal_stage1.json").exists():
        raise FileExistsError("Study already sealed")
    install_blind_audit_hook(write_root=STAGE)
    set_guard_stage("public_inputs", None, None)
    tokenizer = BertTokenizerFast(vocab_file=str(ASSETS / "vocab.txt"))
    manifest = {}
    for view in load_registry()["views"]:
        city = str(view["city_key"])
        set_guard_stage("public_inputs", None, None, active_view=city)
        public = load_city_inputs(city, packs_for(city), tokenizer)
        dest = out / f"{city}.pkl"
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as file:
            pickle.dump(public, file, protocol=5)
        tmp.replace(dest)
        stats = {}
        for d, item in public.items():
            q = max(map(len, item.q_tokens))
            s = max(len(n) + len(p) for n, p in zip(item.s_tokens, item.policy_tokens))
            stats[d] = {**item.stats, "queries": len(item.site_ids), "schools": len(item.school_ids),
                        "pairs": len(item.site_ids) * len(item.school_ids), "longest_text_tokens_with_specials": q+s+3}
        manifest[city] = {"cache_sha256": sha256_file(dest), "districts": stats}
        print(city, sum(z["pairs"] for z in stats.values()), "pairs, max text",
              max(z["longest_text_tokens_with_specials"] for z in stats.values()), flush=True)
    tracked = sorted(p for p in _GUARD_STATE["opened_files"] if p.startswith("data/"))
    tracked += ["src/multisource_zoning/mgeo_inputs.py", "scripts/prepare_mgeo_inputs.py", "checkpoints/mgeo_paper/vocab.txt"]
    manifest["input_hashes"] = {p: sha256_file(ROOT / p) for p in tracked}
    manifest["access"] = {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()}
    save_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
