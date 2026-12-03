"""Twelve within-city folds with a source-corrected ranker, two decoders and public B0."""
import gc
import json
import pickle
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import BertTokenizerFast

from prepare_mgeo_inputs import ASSETS, ROOT, STAGE, packs_for, save_json
from multisource_zoning.audit_guard import (
    _GUARD_STATE, install_blind_audit_hook, load_registry, set_guard_stage, sha256_file,
)
from multisource_zoning.baselines import (
    calibrate_marginal_on_sources, decode_marginal_target, decode_pure_threshold_site, predict_b0_policy_only,
)
from multisource_zoning.mgeo_inputs import FEATURES
from multisource_zoning.mgeo_model import PairBatches, ZoningMGeo
from multisource_zoning.mgeo_sampling import (
    MGEO_THRESHOLDS, NEAREST_NEGATIVES, RANDOM_NEGATIVES, catalog_prior, corrected_logits,
    fit_sampling_prior, sample_training, sigmoid,
)
from multisource_zoning.policy_cnf import PolicyCNF
from multisource_zoning.v13_data import load_three_source_supervision

SEED = 2026112201
EPOCHS = 4
LR, HEAD_LR = 2e-5, 1e-3
ARMS = ["MGeo_End2End", "MGeo_RuleFiltered"]
ORDER = {"changsha": ["天心区", "芙蓉区", "开福区", "雨花区"], "shenzhen": ["坪山区", "光明区", "龙华区", "龙岗区"],
         "hangzhou": ["临安区", "富阳区", "拱墅区", "萧山区"]}
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
CODE = ["scripts/run_mgeo_stage1.py", "scripts/prepare_mgeo_inputs.py", "src/multisource_zoning/mgeo_inputs.py",
        "src/multisource_zoning/mgeo_model.py", "src/multisource_zoning/mgeo_sampling.py", "src/multisource_zoning/baselines.py",
        "src/multisource_zoning/v13_data.py",
        "src/multisource_zoning/audit_guard.py", "src/multisource_zoning/decoder_constraints.py",
        "src/multisource_zoning/decoder_core.py", "src/multisource_zoning/schemas.py",
        "src/multisource_zoning/policy_cnf.py", "src/multisource_zoning/registry.json",
        "data/shenzhen/compiled_v13/policy_cnf_schools.json"]


def atomic_torch(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def save_arrays(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def fixed_contract():
    manifest_file = STAGE / "public_inputs/manifest.json"
    inputs = json.loads(manifest_file.read_bytes())
    for name, digest in inputs["input_hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Public input changed since preparation: {name}")
    for name in ORDER:
        if sha256_file(STAGE / "public_inputs" / f"{name}.pkl") != inputs[name]["cache_sha256"]:
            raise ValueError(f"Public tensor checksum mismatch: {name}")
    release = json.loads((ASSETS / "artifacts.json").read_bytes())
    for name, record in release.items():
        if sha256_file(ASSETS / name) != record["sha256"]:
            raise ValueError(f"Release checksum mismatch: {name}")
    pooler = json.loads((ASSETS / "pooler_source.json").read_bytes())
    if pooler["sha256"] != sha256_file(ASSETS / "bert_pooler.npz"):
        raise ValueError("Base pooler checksum mismatch")
    return {"schema": "mgeo_cross_encoder_lodo_corrected_v2", "order": ORDER, "seed": SEED, "arms": ARMS,
            "baselines": ["B0_PolicyOnly", "PACEZone_XGB"],
            "model": "SIGIR paper pretrained MGeo, frozen native GIS, joint text/query-map/school-map encoder",
            "maximum_epochs": EPOCHS, "source_selection": "best group Jaccard of source-calibrated independent decoder",
            "lr_backbone": LR, "lr_task_head": HEAD_LR, "precision": str(DTYPE),
            "loss": "per-pair BCEWithLogitsLoss", "negatives": {"nearest": NEAREST_NEGATIVES, "random": RANDOM_NEGATIVES,
                "random_pool": "other eligible same-district negatives first, then remaining eligible negatives without replacement"},
            "threshold_grid": MGEO_THRESHOLDS,
            "prior_correction": "raw - log(max(1, catalog size - mean positives per source training site) / mean sampled negatives per source training site)",
            "features": FEATURES, "full_candidates": True, "target_labels": False,
            "map_identity": "unseen OSM identities use ID 2 with an active attention slot",
            "map_layers": "OSM roads in both cities, public administrative areas where available",
            "barriers": "observed line intersections up to 4500 m; missingness flag beyond this distance",
            "release": release, "pooler": pooler, "public_manifest_sha256": sha256_file(manifest_file),
            "software": {"torch": torch.__version__, "device": torch.cuda.get_device_name()},
            "code_hashes": {p: sha256_file(ROOT / p) for p in CODE}}


@torch.inference_mode()
def full_scores(model, batcher, queries, label):
    model.eval()
    n = len(batcher.data.school_ids)
    qs, ss = np.repeat(queries, n), np.tile(np.arange(n), len(queries))
    scores = np.full(len(qs), np.nan, dtype=np.float32)
    start = time.monotonic()
    count = 0
    last_log = start
    with torch.autocast("cuda", dtype=DTYPE):
        for ix in batcher.batching(qs, ss, training=False):
            scores[ix] = batcher.logits(model, qs[ix], ss[ix]).cpu().numpy()
            count += len(ix)
            if time.monotonic() - last_log > 180:
                print(f"{label}: {count:,}/{len(qs):,} pairs ({count/(time.monotonic()-start):.1f}/s)", flush=True)
                last_log = time.monotonic()
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"Non-finite scores for {label}")
    duration = time.monotonic() - start
    return scores.reshape(len(queries), n), {"pairs": len(scores), "seconds": round(duration, 2),
                                            "pairs_per_second": round(len(scores) / duration, 2)}


@torch.inference_mode()
def check_maps(model, batcher, idx):
    model.eval()
    q = np.resize(idx[:12], 12)
    s = np.asarray([np.argmin(batcher.data.ranks[x]) for x in q])
    with torch.autocast("cuda", dtype=DTYPE):
        normal = batcher.logits(model, q, s)
        altered = batcher.logits(model, q, s, perturb=True)
        raw = batcher.data.q_gis[q].copy()
        raw[:, 1:] = 0
        removed, _ = model.geographic_context(raw)
        repr_change = (batcher.maps[0][q, 0].float() - removed[:, 0].float()).abs().amax().item()
    delta = float((normal - altered).abs().max())
    if delta <= 0 or repr_change <= 0:
        raise ValueError(f"GIS branch failed the source-only perturbation: {repr_change}, {delta}")
    return {"source_examples": len(q), "max_abs_gis_cls_change": repr_change, "max_abs_joint_logit_change": delta}


def train(model, batchers, packs, sup, sources, fold, rng, prior):
    names_params = [(k, v) for k, v in model.named_parameters() if v.requires_grad]
    heads = ("myclassifier.", "spatial_head.", "gis_type.")
    opt = torch.optim.AdamW([{"params": [p for k, p in names_params if not k.startswith(heads)], "lr": LR},
                             {"params": [p for k, p in names_params if k.startswith(heads)], "lr": HEAD_LR}],
                            weight_decay=0.02, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=DTYPE == torch.float16)
    best = -1
    history = []
    for e in range(EPOCHS):
        t0 = time.monotonic()
        model.train()
        model.gis_encoder.eval()
        data = {d: sample_training(batchers[d].data, sup[d], rng) for d in sources}
        for d, (_, _, labels) in data.items():
            counts = prior["by_source"][d]
            if (np.count_nonzero(labels > 0.5) != counts["positive_pairs"]
                    or np.count_nonzero(labels <= 0.5) != counts["sampled_negative_pairs"]):
                raise ValueError(f"Negative sampling counts disagree for {d}")
        work = [(d, ix) for d in sources for ix in batchers[d].batching(*data[d][:2], training=True, rng=rng)]
        rng.shuffle(work)
        total_loss, seen = 0.0, 0
        last_log = time.monotonic()
        for step, (d, ix) in enumerate(work):
            progress = (e + (step+1) / len(work)) / EPOCHS
            scale = min(1.0, progress / 0.07) * max(0.12, (1 - progress) / 0.93)
            for group, initial in zip(opt.param_groups, [LR, HEAD_LR]):
                group["lr"] = scale * initial
            q, s, y = data[d]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=DTYPE):
                logits = batchers[d].logits(model, q[ix], s[ix])
                loss = F.binary_cross_entropy_with_logits(logits, torch.as_tensor(y[ix], device="cuda"))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for _, p in names_params], 1.0)
            scaler.step(opt)
            scaler.update()
            seen += len(ix)
            total_loss += loss.detach().item() * len(ix)
            if time.monotonic() - last_log > 120:
                print(f"{fold.name} epoch {e+1}: {step+1}/{len(work)} updates, BCE {total_loss/seen:.4f}", flush=True)
                last_log = time.monotonic()
        if not np.isfinite(total_loss):
            raise FloatingPointError("Non-finite training loss")
        raw_val = {}
        for d in sources:
            raw_val[d], _ = full_scores(model, batchers[d], sup[d]["va_idx"], f"source {d}")
        val = {d: sigmoid(corrected_logits(raw_val[d], prior)) for d in sources}
        multi, threshold, score = calibrate_marginal_on_sources(packs, sup, sources, val, threshold_grid=MGEO_THRESHOLDS,
                                                               policy_rules=False)
        hist = {"epoch": e+1, "source_pairs": seen, "mean_BCE": total_loss / seen, "source_validation_J": score,
                "threshold": threshold, "allow_multi": multi, "seconds": round(time.monotonic()-t0, 2)}
        history.append(hist)
        print(f"{fold.name} {hist}", flush=True)
        if score > best:
            best = score
            atomic_torch(fold / "best.pt", {n: p.detach().cpu() for n, p in names_params})
            save_arrays(fold / "source_validation.npz", **raw_val)
            best_epoch = e+1
    save_json(fold / "training.json", {"selected_epoch": best_epoch, "history": history})


def verify_fold(fold, contract_hash):
    summary = json.loads((fold / "complete.json").read_bytes())
    if summary["contract_sha256"] != contract_hash:
        raise ValueError(f"Fold contract mismatch: {fold}")
    for name, digest in summary["files"].items():
        if sha256_file(fold / name) != digest:
            raise ValueError(f"Fold file changed: {fold / name}")
    return summary


def run_fold(city, target, packs, batchers, view, initial, pooler, contract_hash):
    fold = STAGE / "folds" / city / target
    fold.mkdir(parents=True, exist_ok=True)
    if (fold / "complete.json").is_file():
        return verify_fold(fold, contract_hash)
    fold_id = city + "/" + target
    sources = [d for d in view["districts"] if d != target]
    srcdir = ROOT / view["source_supervision_dir"]
    sup = load_three_source_supervision({"sup_dir": srcdir}, {**view, "view_id": fold_id}, sources, target, fingerprint=True)
    sup_hashes = {d: sup[d]["source_sha256"] for d in sources}
    prior = fit_sampling_prior(sup, sources)
    for d in sources:
        g = np.array(packs[d]["groups"])
        if set(g[sup[d]["tr_idx"]]) & set(g[sup[d]["va_idx"]]):
            raise ValueError(f"Training and validation groups overlap in {d}")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)
    model = ZoningMGeo(ASSETS)
    load_info = model.load_paper(initial, pooler)
    model.cuda()
    for item in batchers.values():
        if item.maps is None:
            item.cache_maps(model)
    smoke = check_maps(model, batchers[sources[0]], sup[sources[0]]["tr_idx"])
    save_json(fold / "source_smoke.json", {"fold": fold_id, **smoke, "weights": load_info})
    print(f"START {fold_id} map smoke {smoke}", flush=True)
    cfg_file = fold / "fit_inputs.json"
    fit_inputs = {"contract_sha256": contract_hash, "source_supervision_sha256": sup_hashes, "sampling_prior": prior}
    if cfg_file.exists() and json.loads(cfg_file.read_bytes()) != fit_inputs:
        raise ValueError(f"Unfinished fold has different inputs: {fold_id}")
    save_json(cfg_file, fit_inputs)
    if not (fold / "training.json").exists():
        train(model, batchers, packs, sup, sources, fold, rng, prior)
    selected = torch.load(fold / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(selected) != expected:
        raise ValueError("Selected weights do not match the trainable parameter set")
    model.load_state_dict(selected, strict=False)
    with np.load(fold / "source_validation.npz") as f:
        val = {d: sigmoid(corrected_logits(f[d], prior)) for d in sources}
    m1, t1, j1 = calibrate_marginal_on_sources(packs, sup, sources, val, threshold_grid=MGEO_THRESHOLDS, policy_rules=False)
    m2, t2, j2 = calibrate_marginal_on_sources(packs, sup, sources, val, threshold_grid=MGEO_THRESHOLDS)
    del sup, val
    set_guard_stage("infer_target", target, None, active_view=fold_id + "/infer")
    pk = packs[target]
    queries = np.asarray(pk["target_candidate_queries"], dtype=int)
    scores, timing = full_scores(model, batchers[target], queries, fold_id + " target")
    calibrated = corrected_logits(scores, prior)
    probabilities = sigmoid(calibrated)
    pure = [[pk["school_ids"][k] for k in decode_pure_threshold_site(row, t1, m1)] for row in probabilities]
    ruled, rule_audit = decode_marginal_target(pk, queries, probabilities, m2, t2, arm_label="MGeo_RuleFiltered",
                                              orig_manifest=pk.get("decision_manifest"))
    b0, _ = predict_b0_policy_only(pk, queries, orig_manifest=pk.get("decision_manifest"))
    save_arrays(fold / "scores.npz", logits=scores, calibrated_logits=calibrated, school_ids=np.asarray(pk["school_ids"]),
                site_ids=np.asarray(pk["site_ids"])[queries], q=queries)
    records = [{"district": target, "site_id": pk["site_ids"][q], "group": str(pk["groups"][q]), "q": int(q),
                "predictions": {ARMS[0]: u, ARMS[1]: v, "B0_PolicyOnly": b}} for q, u, v, b in zip(queries, pure, ruled, b0)]
    save_json(fold / "predictions.json", records)
    scope = _GUARD_STATE["opened_by_view"]
    stage_access = {key: sorted(scope.get(key, ())) for key in (fold_id, fold_id+"/infer")}
    # Record the first fitting process's view, including source supervision reads on a resumed run.
    save_json(fold / "access.json", stage_access)
    tracked = ["source_smoke.json", "fit_inputs.json", "training.json", "best.pt", "source_validation.npz",
               "scores.npz", "predictions.json", "access.json"]
    result = {"contract_sha256": contract_hash, "sources": sources, "target": target, "rows": len(records),
              "source_supervision_sha256": sup_hashes, "sampling_prior": prior,
              "directory_priors": {d: catalog_prior(len(packs[d]["school_ids"]), prior) for d in packs},
              "target_scoring": timing, "rules_audit": rule_audit,
              "calibration": {ARMS[0]: [m1,t1,j1], ARMS[1]: [m2,t2,j2]},
              "files": {name: sha256_file(fold/name) for name in tracked}}
    save_json(fold / "complete.json", result)
    print(f"SEALED FOLD {fold_id} {timing}", flush=True)
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This run requires the registered CUDA device")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    STAGE.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=STAGE)
    registry = load_registry()
    set_guard_stage("setup", None, None, active_view="setup")
    contract = fixed_contract()
    cpath = STAGE / "contract.json"
    if cpath.exists() and json.loads(cpath.read_bytes()) != json.loads(json.dumps(contract)):
        raise ValueError("Run contract changed since the previous invocation")
    save_json(cpath, contract)
    chash = sha256_file(cpath)
    initial = torch.load(ASSETS / "mgeo_pretrain_mm.pth", map_location="cpu", weights_only=True, mmap=True)["model"]
    with np.load(ASSETS / "bert_pooler.npz") as f:
        pooler = {k: torch.from_numpy(f[k].copy()) for k in f.files}
    tok = BertTokenizerFast(vocab_file=str(ASSETS / "vocab.txt"))
    pred_dir = STAGE / "predictions"
    pred_dir.mkdir(exist_ok=True)
    views = []
    for city, order in ORDER.items():
        set_guard_stage("public_inputs", None, None, active_view=city+"/public")
        with (STAGE / "public_inputs" / f"{city}.pkl").open("rb") as f:
            public = pickle.load(f)
        packs = packs_for(city)
        view = next(v for v in registry["views"] if v["view_id"] == city+"_pure_policy")
        if view.get("policy_cnf_path"):
            cnf = json.loads((ROOT / view["policy_cnf_path"]).read_bytes())
            for d in packs:
                packs[d]["dom"] = PolicyCNF(cnf[d])
        batches = {d: PairBatches(public[d], "cuda", tok.cls_token_id, tok.sep_token_id) for d in packs}
        records, fold_hashes = [], {}
        for d in order:
            run_fold(city, d, packs, batches, view, initial, pooler, chash)
            folder = STAGE / "folds" / city / d
            fold_hashes[d] = sha256_file(folder / "complete.json")
            records.extend(json.loads((folder / "predictions.json").read_bytes()))
            gc.collect()
            torch.cuda.empty_cache()
        rel = "predictions/predictions_"+city+"_pure_policy.json"
        save_json(STAGE / rel, {"view_id": city+"_pure_policy", "fold_hashes": fold_hashes, "rows": records})
        views.append({"city": city, "pred_file": rel, "rows": len(records), "sha256": sha256_file(STAGE / rel),
                      "folds": fold_hashes})
        del public, packs, batches
    if [z["rows"] for z in views] != [3931,2047,3659]:
        raise ValueError("Public cohort mismatch")
    set_guard_stage("seal", None, None, active_view="seal")
    audit = {k: sorted(v) for k, v in _GUARD_STATE["opened_by_view"].items()}
    save_json(STAGE / "access.json", audit)
    save_json(STAGE / "seal_stage1.json", {"contract_sha256": chash, "access_sha256": sha256_file(STAGE/"access.json"),
                                          "views": views, "seed": SEED, "folds": sum(len(v["folds"]) for v in views),
                                          "public_rows": sum(v["rows"] for v in views)})
    print("SEALED all 12 folds and 9637 rows", flush=True)


if __name__ == "__main__":
    import msvcrt
    STAGE.mkdir(parents=True, exist_ok=True)
    install_blind_audit_hook(write_root=STAGE)
    with (STAGE / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if not (STAGE / "seal_stage1.json").exists():
            main()
