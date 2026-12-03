"""LODO comparison of the authors' GBeST reranker and its grouped loss extension."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "6")
from multisource_zoning.audit_guard import _GUARD_STATE, install_blind_audit_hook, load_registry, set_guard_stage, sha256_file

UPSTREAM = "19f75f75076d16ee1ad3edac927f2d52e8ea7586"
ARMS = ("BaseScore", "AuthorGBeST", "GroupGBeST")


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def records(pack, queries, logits, supervision=None):
    import numpy as np
    from scipy.special import expit
    xx, nn, labels, positions = [], [], [], []
    for ri, q in enumerate(queries):
        q = int(q)
        rule = pack["rule_records"][q]
        if rule["rule_known"] and rule["rule_school_ids"]:
            continue
        if supervision is not None and not np.any(supervision["labels"][q][supervision["scope_mask"]] > 0.5):
            continue
        avail = np.array([s for s in range(logits.shape[1]) if s not in pack["exc_sets"][q]], dtype=int)
        top = avail[np.argsort(-logits[ri, avail], kind="stable")[:4]]
        if len(top) < 2 or logits[ri, top[0]] - logits[ri, top[1]] > 3.0:
            continue
        prob = expit(logits[ri, top])
        features = np.column_stack((prob, pack["ok_votes"][q, top], pack["part_prob"][q, top],
                                    np.exp(-np.clip(pack["dist_qs"][q, top], 0, 50000) / 650.),
                                    pack["pol_mat"][q, top, 2], pack["pol_mat"][q, top, 3],
                                    pack["same_comm_vote"][q, top]))
        for i, s in enumerate(top):
            if supervision is not None and not supervision["scope_mask"][s]:
                continue
            token = np.zeros((4, 12), dtype=np.float32)
            token[:len(top)] = np.column_stack((features, top == s, pack["adj_compat"][s, top],
                                                 np.full(len(top), prob[i]),
                                                 np.full(len(top), features[i, 1]), features[:, 0] - prob[i]))
            xx.append(token)
            nn.append(len(top))
            positions.append((ri, int(s)))
            if supervision is not None:
                labels.append(int(supervision["labels"][q, s] > 0.5))
    return np.asarray(xx, dtype="f").reshape(-1, 4, 12), nn, labels, positions


def run(out, interpreter, upstream):
    worker = ROOT / "scripts/official_settree_worker.py"
    if subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip() != UPSTREAM:
        raise ValueError("Unexpected upstream Set-Tree commit")
    if subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain", "--", "settree"], text=True).strip():
        raise ValueError("Upstream estimator has local changes")
    install_blind_audit_hook(write_root=out)
    if (out / "seal.json").exists():
        raise FileExistsError("Existing sealed predictions; use another --out to retrain")
    import numpy as np
    import torch
    from multisource_zoning.decoder import calibrate_auto_only_standalone, decode_target_unified
    from multisource_zoning.set_tabm import build_fold_gpu_cache, reload_set_tabm_3seeds
    from multisource_zoning.v13_data import attach_source_val_preds, load_compiled_city_view, load_three_source_supervision

    reg = load_registry()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    contract = {"upstream": UPSTREAM, "script": sha256_file(Path(__file__)), "worker": sha256_file(worker),
                "arms": ARMS, "candidate_limit": 4, "max_top2_logit_gap": 3., "tree_weight": .35,
                "sources": "source validation queries with scoped labels; base checkpoints fit on source training queries",
                "decoder": "same source-calibrated AutoRegime, common policy weight (0.75,0.25)",
                "target_label_access": False, "seeds": reg["seeds"], "registry": sha256_file(ROOT / "src/multisource_zoning/registry.json")}
    atomic(out / "contract.json", contract)
    tag = sha256_file(out / "contract.json")
    pred_files = {}
    for cfg in reg["views"]:
        city, view = cfg["city_key"], cfg["view_id"]
        set_guard_stage("public_inputs", None, None, active_view=view)
        cmp = load_compiled_city_view(cfg, dict(reg, pubref_weight_grid=[(.75, .25)]))
        packs, neural = cmp["u_hard_g1"], cmp["neural_u"]
        rows, audits = [], {}
        for target in cfg["districts"]:
            key = view + "/" + target
            sources = [d for d in cfg["districts"] if d != target]
            sup = load_three_source_supervision(cmp, dict(cfg, view_id=key), sources, target)
            sup_hash = {s: sha256_file(cmp["sup_dir"] / (s + ".npz")) for s in sources}
            fold = out / "folds" / city / (target + ".json")
            pk = packs[target]
            q = pk["target_candidate_queries"]
            ckdir = ROOT / cfg["checkpoints_dir"] / target
            public_files = [ROOT / cfg["compiled_dir"] / (d + suf) for d in cfg["districts"] for suf in ("_pack.pkl.gz", "_neural.npz")]
            if cfg.get("policy_cnf_path"):
                public_files.append(ROOT / cfg["policy_cnf_path"])
            inputs = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in [*public_files, ckdir / "fold_meta.json", *sorted(ckdir.glob("*.pt"))]}
            if fold.exists() and fold.with_suffix(".sha256").exists() and sha256_file(fold) == fold.with_suffix(".sha256").read_text().strip():
                doc = json.loads(fold.read_text(encoding="utf-8"))
                if (doc["tag"], doc["audit"]["supervision"], doc["audit"]["inputs"]) != (tag, sup_hash, inputs):
                    raise ValueError("Fold input/code changed; use a fresh --out")
                rows.extend(doc["rows"])
                audits[target] = doc["audit"]
                continue
            print(key, "loading base and preparing marked candidate sets", flush=True)
            gpu = build_fold_gpu_cache(sources, neural, packs, sup, neural[target], q, device)
            scored = reload_set_tabm_3seeds(seeds=reg["seeds"], sources=sources, packs_by_sd=packs, src_sup=sup,
                                            fold_gpu=gpu, ckpt_fold_dir=ckdir, device=device)
            del gpu
            xs, ns, ys, gs = [], [], [], []
            offset = 0
            for d in sources:
                vx, vn, vy, vp = records(packs[d], sup[d]["va_idx"], scored["va_lg"][d], sup[d])
                xs.append(vx)
                ns.extend(vn)
                ys.extend(vy)
                gs.extend(offset + i for i, _ in vp)
                offset += len(sup[d]["va_idx"])
            tpk, cal = calibrate_auto_only_standalone(cmp["g2_grid_packs"],
                attach_source_val_preds(sup, sources, scored["va_lg"], scored["va_at"]), sources, target)
            set_guard_stage("infer_target", target, None, active_view=key)
            initial = scored["tgt_lg"]
            xp, pn, _, pos = records(pk, q, initial)
            print(key, "author/group tree training records", len(ys), "prediction records", len(pos), flush=True)
            fold.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=fold.parent) as temp:
                job, result = Path(temp) / "job.npz", Path(temp) / "result.npz"
                np.savez(job, train=np.concatenate(xs), train_n=ns, groups=gs, y=ys, predict=xp, predict_n=pn)
                subprocess.run([str(interpreter), "-B", "-X", "utf8", str(worker), str(upstream), str(job), str(result)], check=True)
                with np.load(result, allow_pickle=False) as z:
                    trees = [z["author"], z["group"]]
                    attention, n_pairs = json.loads(z["attention"].item()), int(z["pairs"])
            preds, policy = {}, {}
            for n, arm in enumerate(ARMS):
                lg = initial.copy()
                if n and pos:
                    ri, si = np.array(pos).T
                    lg[ri, si] += .35 * np.clip(trees[n - 1] - lg[ri, si], -3.0, 3.0)
                preds[arm], policy[arm] = decode_target_unified(tpk, cal, q, lg, scored["tgt_at"],
                                             arm_label=arm, orig_manifest=pk.get("decision_manifest"))
                if policy[arm]["policy_violations"] or policy[arm]["empty_predictions"]:
                    raise ValueError("Policy/empty violation")
            audit = {"sources": sources, "supervision": sup_hash, "inputs": inputs, "train_focal_pairs": len(ys),
                     "positive_negative_pairs": n_pairs, "target_focal_pairs": len(pos), "target_sites": len(q),
                     "conditional_subset_nodes": attention, "checkpoint_hashes": scored["ckpt_sha256"], "policy": policy,
                     "supervision_reads": sorted(p for p in _GUARD_STATE["opened_by_view"][key] if "/source_supervision/" in p)}
            folded = [{"district": target, "site_id": str(pk["site_ids"][qi]), "q": int(qi), "group": str(pk["groups"][qi]),
                       "predictions": {a: preds[a][j] for a in ARMS}} for j, qi in enumerate(q)]
            atomic(fold, {"tag": tag, "audit": audit, "rows": folded})
            fold.with_suffix(".sha256").write_text(sha256_file(fold), encoding="ascii")
            rows.extend(folded)
            audits[target] = audit
            print(key, "saved", attention, flush=True)
        if len(rows) != cfg["expected_stage1_rows"]:
            raise ValueError("Unexpected site count")
        pred = out / "predictions" / ("predictions_" + view + ".json")
        atomic(pred, {"rows": rows, "fold_audits": audits})
        pred_files[pred.relative_to(out).as_posix()] = sha256_file(pred)
        del cmp, neural, packs
        gc.collect()
    set_guard_stage("seal", None, None, active_view="seal")
    atomic(out / "access.json", {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()})
    atomic(out / "seal.json", {"files": pred_files, "contract": tag, "access": sha256_file(out / "access.json")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--interpreter", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/official_settree_20261201/stage1_blind")
    arg = ap.parse_args()
    run(arg.out.resolve(), arg.interpreter.resolve(), arg.upstream.resolve())
