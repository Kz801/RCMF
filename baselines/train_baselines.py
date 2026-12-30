import argparse
import copy
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.models import BASELINE_NAMES, BaselineLoss, DeepEnsembleBaseline, build_baseline_model

DATASETS: Tuple[str, ...] = ("daic_woz", "e_daic", "cmdc", "d_vlog")
DATASET_LOADER_FN: Dict[str, str] = {
    "daic_woz": "load_daic_woz_data",
    "e_daic": "load_e_daic_data",
    "cmdc": "load_cmdc_data",
    "d_vlog": "load_dvlog_data",
}


def _is_valid_json(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return isinstance(obj, dict) and len(obj) > 0
    except Exception:
        return False


def _is_valid_npz(path: Path, req_keys: Tuple[str, ...] = ()) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path, allow_pickle=False) as nz:
            for k in req_keys:
                if k not in nz.files:
                    return False
                if int(nz[k].size) == 0:
                    return False
        return True
    except Exception:
        return False


def _is_valid_baseline_dir(
    sdir: Path,
    ds: str,
    require_conformal: bool,
) -> Tuple[bool, bool]:

    if ds == "cmdc":
        ckpts_ok = all((sdir / f"fold{f}_last.pt").is_file() and (sdir / f"fold{f}_last.pt").stat().st_size > 0 for f in range(1, 6))
        main_ok = (
            _is_valid_json(sdir / "metrics.json")
            and _is_valid_npz(sdir / "oof_test_last.npz", ("pids", "y_true", "y_pred"))
            and ckpts_ok
        )
        conf_ok = (not require_conformal) or _is_valid_npz(
            sdir / "nested_conformal.npz", ("cal_outer_fold", "cal_y_true", "test_y_true")
        )
        return main_ok, conf_ok

    main_ok = (
        _is_valid_json(sdir / "metrics.json")
        and _is_valid_npz(sdir / "stage1_dev_last.npz", ("pids", "y_true", "y_pred"))
        and _is_valid_npz(sdir / "stage1_test_last.npz", ("pids", "y_true", "y_pred"))
        and _is_valid_npz(sdir / "stage2_test_last.npz", ("pids", "y_true", "y_pred"))
        and (sdir / "best_dev.pt").is_file()
        and (sdir / "test_last.pt").is_file()
    )
    conf_ok = (not require_conformal) or _is_valid_npz(
        sdir / "cv_conformal.npz", ("cal_fold_ids", "cal_y_true", "test_y_pred_folds")
    )
    return main_ok, conf_ok


def _copy_or_link_dir_contents(src_dir: Path, dst_dir: Path, reuse_mode: str = "copy") -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if not item.is_file():
            continue
        dst_item = dst_dir / item.name
        if dst_item.exists() or dst_item.is_symlink():
            continue
        if reuse_mode == "symlink":
            try:
                os.symlink(item.resolve(), dst_item)
                continue
            except OSError:
                pass
        shutil.copy2(item, dst_item)


def _try_reuse_baseline(
    ds: str,
    baseline: str,
    seed: int,
    out_dir: Path,
    reuse_from: Optional[Path],
    reuse_mode: str,
    require_conformal: bool,
    force: bool,
) -> bool:
    if force:
        return False
    dst = out_dir / "baselines" / ds / baseline / f"seed{seed}"
    dst_main, dst_conf = _is_valid_baseline_dir(dst, ds, require_conformal)
    if dst_main and dst_conf:
        return False


    if reuse_from is not None:
        src = reuse_from / ds / baseline / f"seed{seed}"
        if src.is_dir():
            src_main, src_conf = _is_valid_baseline_dir(src, ds, require_conformal)
            if src_main and src_conf:
                _copy_or_link_dir_contents(src, dst, reuse_mode=reuse_mode)
                print(f"[REUSE:{reuse_mode}] baseline={baseline} | {ds} | seed={seed} <- {src}")
                return True


    if baseline == "ridge" and int(seed) != 42:
        for cand_root in (out_dir / "baselines", reuse_from):
            if cand_root is None:
                continue
            src42 = cand_root / ds / "ridge" / "seed42"
            if src42.is_dir():
                s_main, s_conf = _is_valid_baseline_dir(src42, ds, require_conformal)
                if s_main and s_conf:
                    _copy_or_link_dir_contents(src42, dst, reuse_mode=reuse_mode)
                    print(f"[REUSE-RIDGE:{reuse_mode}] baseline=ridge | {ds} | seed={seed} <- {src42}")
                    return True
    return False


def _load_ds_modules(ds: str) -> Tuple[Any, Any]:
    ds_dir = (PROJECT_ROOT / ds).resolve()
    other_ds_dirs = {
        str((PROJECT_ROOT / d).resolve())
        for d in DATASETS
        if d != ds
    }
    sys.modules.pop("dataset", None)
    sys.modules.pop("model", None)
    sys.modules.pop("train", None)
    sys.path[:] = [str(ds_dir)] + [p for p in sys.path if p != str(ds_dir) and p not in other_ds_dirs]

    def _imp(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, str(path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {name} from {path}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    dataset_mod = _imp("dataset", ds_dir / "dataset.py")
    train_mod = _imp("train", ds_dir / "train.py")
    return dataset_mod, train_mod


def _stratified_kfold_fallback(strata: List[int], n_splits: int, seed: int) -> List[Tuple[List[int], List[int]]]:
    rng = random.Random(seed)
    by_stratum: Dict[int, List[int]] = {}
    for idx, s in enumerate(strata):
        by_stratum.setdefault(int(s), []).append(idx)
    fold_tests: List[List[int]] = [[] for _ in range(n_splits)]
    for s_key in sorted(by_stratum.keys()):
        idxs = list(by_stratum[s_key])
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            fold_tests[pos % n_splits].append(idx)
    n_total = len(strata)
    return [
        ([i for i in range(n_total) if i not in set(fold_tests[k])], sorted(fold_tests[k]))
        for k in range(n_splits)
    ]


def build_stratified_5fold_splits(
    train_dev_subs: List[dict],
    task_type: str,
    n_splits: int = 5,
    split_seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    n_total = len(train_dev_subs)
    ys = np.asarray([float(rec["y"]) for rec in train_dev_subs], dtype=np.float64)
    if task_type == "binary":
        strata = [int(y >= 0.5) for y in ys]
    else:
        order = np.argsort(ys, kind="mergesort")
        bins = np.empty(n_total, dtype=np.int64)
        for rank_pos, orig_idx in enumerate(order):
            bins[orig_idx] = min(n_splits - 1, (rank_pos * n_splits) // n_total)
        strata = bins.tolist()

    try:
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(split_seed))
        return [(tr.tolist(), te.tolist()) for tr, te in skf.split(np.zeros(n_total), np.asarray(strata))]
    except Exception:
        return _stratified_kfold_fallback(strata, n_splits=n_splits, seed=int(split_seed))


@torch.no_grad()
def evaluate_baseline_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    active_mods: Tuple[str, ...],
    train_mod: Any,
    task_type: str,
    cutoff: float,
    device: str,
) -> Tuple[dict, dict]:
    model.eval()
    preds_all, probs_all, logits_all = [], [], []
    std_all, sig_all, va_all, vd_all = [], [], [], []
    q05_all, q95_all, w_sub_all, labels_all = [], [], [], []
    raw_mu_all, raw_sig_all = [], []

    for batch_cpu in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch_cpu.items()}
        pred_b, aux_b = model(batch, active_mods=active_mods)
        preds_all.append(pred_b.detach().cpu().float().view(-1))
        probs_all.append(aux_b["probs"].detach().cpu().float())
        logits_all.append(aux_b["logits"].detach().cpu().float())
        std_all.append(aux_b["y_std_pred"].detach().cpu().float().view(-1))
        sig_all.append(aux_b["sigma_total"].detach().cpu().float().view(-1))
        va_all.append(aux_b["var_alea"].detach().cpu().float().view(-1))
        vd_all.append(aux_b["var_disagree"].detach().cpu().float().view(-1))
        q05_all.append(aux_b["q05"].detach().cpu().float().view(-1))
        q95_all.append(aux_b["q95"].detach().cpu().float().view(-1))
        w_sub_all.append(aux_b["w_sub"].detach().cpu().float())
        labels_all.append(batch["y"].detach().cpu().float().view(-1))
        raw_mu_all.append(aux_b["raw_mu"].detach().cpu().float().view(-1))
        raw_sig_all.append(aux_b["raw_sigma"].detach().cpu().float().view(-1))

    preds = torch.cat(preds_all, dim=0)
    probs = torch.cat(probs_all, dim=0)
    logits = torch.cat(logits_all, dim=0)
    y_std_pred = torch.cat(std_all, dim=0)
    sigma_total = torch.cat(sig_all, dim=0)
    var_alea = torch.cat(va_all, dim=0)
    var_disagree = torch.cat(vd_all, dim=0)
    q05 = torch.cat(q05_all, dim=0)
    q95 = torch.cat(q95_all, dim=0)
    w_sub = torch.cat(w_sub_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    raw_mu = torch.cat(raw_mu_all, dim=0)
    raw_sig = torch.cat(raw_sig_all, dim=0)
    pids = [str(rec["pid"]) for rec in loader.dataset.records]
    y_std_target = float(model.y_std.detach().cpu().item())

    metrics = train_mod.compute_metrics(
        preds=preds,
        labels=labels,
        cutoff=cutoff,
        task_type=task_type,
        probs=probs,
        y_std_pred=y_std_pred,
        q05=q05,
        q95=q95,
        taus=model.taus,
        delta_tau=model.delta_tau,
        logits=logits,
        delta_tau_tilde=float(model.get_delta_tau_tilde().detach().cpu().item()),
    )

    loss_fn = BaselineLoss(task_type=task_type)
    val_nll = float(loss_fn({"raw_mu": raw_mu, "raw_sigma": raw_sig}, labels).item())
    metrics["val_logscore"] = val_nll

    zeros_vec = torch.zeros_like(preds)
    bundle = {
        "pids": pids,
        "preds": preds,
        "probs": probs,
        "logits": logits,
        "std_pred": y_std_pred,
        "sigma_total": sigma_total,
        "y_std_target": y_std_target,
        "var_alea": var_alea,
        "var_disagree": var_disagree,
        "delta_syn_abs": zeros_vec,
        "q05": q05,
        "q95": q95,
        "w_sub": w_sub,
        "w_sub_lat": w_sub,
        "syn_ratio": zeros_vec,
        "labels": labels,
    }
    return metrics, bundle


def _save_eval_npz(path: Path, bundle: dict) -> None:
    payload = {
        "pids": np.asarray(bundle["pids"], dtype=str),
        "y_true": bundle["labels"].numpy(),
        "y_pred": bundle["preds"].numpy(),
        "probs": bundle["probs"].numpy(),
        "logits": bundle["logits"].numpy(),
        "y_std_pred": bundle["std_pred"].numpy(),
        "sigma_total": bundle["sigma_total"].numpy(),
        "y_std_target": np.asarray(float(bundle["y_std_target"]), dtype=np.float32),
        "var_alea": bundle["var_alea"].numpy(),
        "var_disagree": bundle["var_disagree"].numpy(),
        "q05": bundle["q05"].numpy(),
        "q95": bundle["q95"].numpy(),
        "w_sub": bundle["w_sub"].numpy(),
        "w_sub_lat": bundle["w_sub_lat"].numpy(),
        "syn_ratio": bundle["syn_ratio"].numpy(),
        "delta_syn_abs": bundle["delta_syn_abs"].numpy(),
    }
    np.savez(path, **payload)


def _train_baseline_stage(
    baseline: str,
    dataset_mod: Any,
    train_mod: Any,
    tr_subs: List[dict],
    tr_idx: List[int],
    ev_subs: List[dict],
    ev_idx: List[int],
    stats: Dict[str, dict],
    active_mods: Tuple[str, ...],
    task_type: str,
    y_min: float,
    y_max: float,
    num_thresholds: int,
    cutoff: float,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    eta_min: float,
    grad_clip: float,
    clip_z: float,
    feat_dropout: float,
    device: str,
    lock_epoch: Optional[int] = None,
    lock_epoch_val_loss: Optional[int] = None,
    track_best: bool = True,
) -> dict:
    dims = {m: int(stats[m]["out_dim"]) for m in active_mods}
    tgt_stats = stats.get("target", {"mean": 0.0, "std": 1.0})

    ev_loader = dataset_mod.build_dataloader(
        ev_subs,
        ev_idx,
        stats=stats,
        clip_z=clip_z,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        mods=active_mods,
    )

    if baseline == "ridge":
        train_mod.set_seed(seed)
        tr_loader = dataset_mod.build_dataloader(
            tr_subs,
            tr_idx,
            stats=stats,
            clip_z=clip_z,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            mods=active_mods,
        )
        model = build_baseline_model(
            baseline, dims, task_type, y_min, y_max, num_thresholds, feat_dropout=0.0
        ).to(device)
        model.set_target_stats(float(tgt_stats["mean"]), float(tgt_stats["std"]))
        model.fit_from_loader(tr_loader)
        ev_metrics, ev_bundle = evaluate_baseline_loader(
            model, ev_loader, active_mods, train_mod, task_type, cutoff, device
        )
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        res = {
            "last_metrics": ev_metrics,
            "last_eval": ev_bundle,
            "last_state_dict": copy.deepcopy(sd),
            "locked_metrics": ev_metrics if lock_epoch is not None else None,
            "locked_eval": ev_bundle if lock_epoch is not None else None,
            "locked_state_dict": copy.deepcopy(sd) if lock_epoch is not None else None,
            "locked_val_loss_metrics": ev_metrics if lock_epoch_val_loss is not None else None,
        }
        if track_best:
            res.update({
                "best_epoch": 1,
                "best_metrics": ev_metrics,
                "best_eval": ev_bundle,
                "best_state_dict": sd,
                "best_val_loss_epoch": 1,
                "best_val_loss_metrics": ev_metrics,
            })
        return res


    criterion = BaselineLoss(task_type=task_type)

    if baseline == "deep_ensemble":
        train_mod.set_seed(seed)
        model = DeepEnsembleBaseline(
            dims=dims,
            task_type=task_type,
            y_min=y_min,
            y_max=y_max,
            num_thresholds=num_thresholds,
            feat_dropout=feat_dropout,
            n_members=5,
        ).to(device)
        model.set_target_stats(float(tgt_stats["mean"]), float(tgt_stats["std"]))


        member_loaders = []
        member_opts = []
        member_scheds = []
        for e_idx, mem in enumerate(model.members):
            sub_seed = int(seed) + 101 * e_idx
            train_mod.set_seed(sub_seed)
            for mod in mem.modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
            mem.set_target_stats(float(tgt_stats["mean"]), float(tgt_stats["std"]))
            gen = torch.Generator()
            gen.manual_seed(sub_seed)
            ds_obj = dataset_mod.build_dataloader(
                tr_subs, tr_idx, stats=stats, clip_z=clip_z, batch_size=batch_size,
                shuffle=True, drop_last=False, mods=active_mods,
            ).dataset
            ldr_e = DataLoader(
                ds_obj,
                batch_size=max(1, int(batch_size)),
                shuffle=True,
                drop_last=False,
                generator=gen,
                collate_fn=dataset_mod.build_dataloader(
                    tr_subs, tr_idx, stats=stats, clip_z=clip_z, batch_size=batch_size,
                    shuffle=False, mods=active_mods,
                ).collate_fn,
            )
            opt_e = torch.optim.AdamW(mem.parameters(), lr=lr, weight_decay=weight_decay)
            sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=max(1, epochs), eta_min=eta_min)
            member_loaders.append(ldr_e)
            member_opts.append(opt_e)
            member_scheds.append(sch_e)
    else:
        train_mod.set_seed(seed)
        model = build_baseline_model(
            baseline, dims, task_type, y_min, y_max, num_thresholds, feat_dropout=feat_dropout
        ).to(device)
        model.set_target_stats(float(tgt_stats["mean"]), float(tgt_stats["std"]))
        tr_loader = dataset_mod.build_dataloader(
            tr_subs,
            tr_idx,
            stats=stats,
            clip_z=clip_z,
            batch_size=batch_size,
            shuffle=True,
            drop_last=False,
            mods=active_mods,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=eta_min)

    if track_best:
        best_score = -float("inf")
        best_epoch = 1
        best_metrics = None
        best_eval = None
        best_state_dict = None

        best_vl_score = -float("inf")
        best_vl_epoch = 1
        best_vl_metrics = None

    locked_metrics = None
    locked_eval = None
    locked_state_dict = None
    locked_vl_metrics = None

    last_metrics = None
    last_eval = None

    for epoch in range(1, epochs + 1):
        if baseline == "deep_ensemble":
            for e_idx, mem in enumerate(model.members):
                mem.train()
                opt_e = member_opts[e_idx]
                for batch_cpu in member_loaders[e_idx]:
                    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch_cpu.items()}
                    opt_e.zero_grad()
                    _, aux_tr = mem(batch, active_mods=active_mods)
                    loss = criterion(aux_tr, batch["y"])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mem.parameters(), grad_clip)
                    opt_e.step()
                member_scheds[e_idx].step()
        else:
            model.train()
            for batch_cpu in tr_loader:
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch_cpu.items()}
                optimizer.zero_grad()
                _, aux_tr = model(batch, active_mods=active_mods)
                loss = criterion(aux_tr, batch["y"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            scheduler.step()

        is_lock_ep = lock_epoch is not None and epoch == int(lock_epoch)
        is_lock_vl_ep = lock_epoch_val_loss is not None and epoch == int(lock_epoch_val_loss)
        need_eval = track_best or (epoch == epochs) or is_lock_ep or is_lock_vl_ep
        if need_eval:
            ev_metrics, ev_bundle = evaluate_baseline_loader(
                model, ev_loader, active_mods, train_mod, task_type, cutoff, device
            )

            if track_best:
                score = -float(ev_metrics["nll"]) if task_type == "binary" else -float(ev_metrics["crps"])
                if not math.isnan(score) and score > best_score:
                    best_score = score
                    best_epoch = epoch
                    best_metrics = copy.deepcopy(ev_metrics)
                    best_eval = copy.deepcopy(ev_bundle)
                    best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                vl_score = -float(ev_metrics.get("val_logscore", float("nan")))
                if not math.isnan(vl_score) and vl_score > best_vl_score:
                    best_vl_score = vl_score
                    best_vl_epoch = epoch
                    best_vl_metrics = copy.deepcopy(ev_metrics)

            if is_lock_ep:
                locked_metrics = copy.deepcopy(ev_metrics)
                locked_eval = copy.deepcopy(ev_bundle)
                locked_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if is_lock_vl_ep:
                locked_vl_metrics = copy.deepcopy(ev_metrics)

            if epoch == epochs or track_best:
                last_metrics = ev_metrics
                last_eval = ev_bundle

    last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if track_best:
        if best_state_dict is None:
            best_epoch = epochs
            best_metrics = last_metrics
            best_eval = last_eval
            best_state_dict = copy.deepcopy(last_state_dict)
        if best_vl_metrics is None:
            best_vl_epoch = epochs
            best_vl_metrics = last_metrics

    res = {
        "last_metrics": last_metrics,
        "last_eval": last_eval,
        "last_state_dict": last_state_dict,
        "locked_metrics": locked_metrics,
        "locked_eval": locked_eval,
        "locked_state_dict": locked_state_dict,
        "locked_val_loss_metrics": locked_vl_metrics,
    }
    if track_best:
        res.update({
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "best_eval": best_eval,
            "best_state_dict": best_state_dict,
            "best_val_loss_epoch": best_vl_epoch,
            "best_val_loss_metrics": best_vl_metrics,
        })
    return res


def _make_ckpt_cfg(
    ds: str,
    baseline: str,
    active_mods: Tuple[str, ...],
    dims: Dict[str, int],
    train_mod: Any,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    feat_dropout: float,
    clip_z: float,
) -> dict:
    return {
        "dataset": ds,
        "baseline": baseline,
        "mods": list(active_mods),
        "dims": dims,
        "task_type": train_mod.TASK_TYPE,
        "y_min": float(train_mod.Y_MIN),
        "y_max": float(train_mod.Y_MAX),
        "num_thresholds": int(train_mod.NUM_THRESHOLDS),
        "cutoff": float(train_mod.CUTOFF),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "feat_dropout": float(feat_dropout),
        "clip_z": float(clip_z),
    }


def run_two_stage_baseline(
    ds: str,
    baseline: str,
    seed: int,
    out_dir: Path,
    data_root: Optional[Path],
    run_cv_conformal: bool,
    split_seed: int,
    device: str,
    force: bool,
) -> None:
    sdir = out_dir / "baselines" / ds / baseline / f"seed{seed}"
    main_done, cv_done = _is_valid_baseline_dir(sdir, ds, require_conformal=run_cv_conformal)
    if main_done and cv_done and not force:
        print(f"[SKIP] baseline={baseline} | {ds} | seed={seed} (outputs already exist & verified)")
        return

    dataset_mod, train_mod = _load_ds_modules(ds)
    cache_dir = (data_root / ds) if data_root is not None else train_mod.DATA_CACHE_DIR
    split_csv_dir = train_mod.SPLIT_CSV_DIR
    loader_fn = getattr(dataset_mod, DATASET_LOADER_FN[ds])
    train_dev_subs, test_subs = loader_fn(
        str(cache_dir),
        str(split_csv_dir) if split_csv_dir is not None else None,
        turns_subdir=train_mod.TURNS_SUBDIR,
    )

    tr_idx = [i for i, s in enumerate(train_dev_subs) if s["split"] == "train"]
    dev_idx = [i for i, s in enumerate(train_dev_subs) if s["split"] == "dev"]
    active_mods = tuple(train_mod.MODS)

    epochs = 1 if baseline == "ridge" else 100
    batch_size = 16
    lr = 1e-3
    weight_decay = 0.02
    eta_min = 5e-5
    grad_clip = 2.0
    clip_z = 5.0
    feat_dropout = 0.45

    sdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if not main_done or force:
        print(f"\n[Baseline] {baseline} | {ds} | seed={seed} | Train={len(tr_idx)} Dev={len(dev_idx)} Test={len(test_subs)}")
        train_stats = dataset_mod.compute_fold_stats(train_dev_subs, tr_idx, clip_z=clip_z, mods=active_mods, d_lat=16)
        dims1 = {m: int(train_stats[m]["out_dim"]) for m in active_mods}
        cfg_s1 = _make_ckpt_cfg(ds, baseline, active_mods, dims1, train_mod, seed, epochs, batch_size, lr, weight_decay, feat_dropout, clip_z)

        dev_res = _train_baseline_stage(
            baseline, dataset_mod, train_mod, train_dev_subs, tr_idx, train_dev_subs, dev_idx,
            train_stats, active_mods, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
            int(train_mod.NUM_THRESHOLDS), float(train_mod.CUTOFF), seed, epochs, batch_size, lr,
            weight_decay, eta_min, grad_clip, clip_z, feat_dropout, device,
        )
        best_dev_ep = int(dev_res["best_epoch"])
        best_vl_ep = int(dev_res["best_val_loss_epoch"])

        torch.save({
            "state_dict": dev_res["best_state_dict"],
            "epoch": best_dev_ep,
            "stats": train_mod._to_cpu_tree(train_stats),
            "metrics": train_mod._to_json_safe(dev_res["best_metrics"]),
            "config": cfg_s1,
        }, sdir / "best_dev.pt")
        torch.save({
            "state_dict": dev_res["last_state_dict"],
            "epoch": epochs,
            "stats": train_mod._to_cpu_tree(train_stats),
            "metrics": train_mod._to_json_safe(dev_res["last_metrics"]),
            "config": cfg_s1,
        }, sdir / "stage1_last.pt")
        _save_eval_npz(sdir / "stage1_dev_last.npz", dev_res["last_eval"])


        s1_model = build_baseline_model(
            baseline, dims1, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
            int(train_mod.NUM_THRESHOLDS), feat_dropout=feat_dropout,
        ).to(device)
        s1_model.load_state_dict(dev_res["last_state_dict"])
        s1_te_loader = dataset_mod.build_dataloader(
            test_subs, list(range(len(test_subs))), stats=train_stats, clip_z=clip_z,
            batch_size=batch_size, shuffle=False, drop_last=False, mods=active_mods,
        )
        s1_te_metrics, s1_te_bundle = evaluate_baseline_loader(
            s1_model, s1_te_loader, active_mods, train_mod, train_mod.TASK_TYPE, float(train_mod.CUTOFF), device
        )
        _save_eval_npz(sdir / "stage1_test_last.npz", s1_te_bundle)


        merged_idx = tr_idx + dev_idx
        test_idx = list(range(len(test_subs)))
        merged_stats = dataset_mod.compute_fold_stats(train_dev_subs, merged_idx, clip_z=clip_z, mods=active_mods, d_lat=16)
        dims2 = {m: int(merged_stats[m]["out_dim"]) for m in active_mods}
        cfg_s2 = _make_ckpt_cfg(ds, baseline, active_mods, dims2, train_mod, seed, epochs, batch_size, lr, weight_decay, feat_dropout, clip_z)

        test_res = _train_baseline_stage(
            baseline, dataset_mod, train_mod, train_dev_subs, merged_idx, test_subs, test_idx,
            merged_stats, active_mods, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
            int(train_mod.NUM_THRESHOLDS), float(train_mod.CUTOFF), seed, epochs, batch_size, lr,
            weight_decay, eta_min, grad_clip, clip_z, feat_dropout, device,
            lock_epoch=best_dev_ep, lock_epoch_val_loss=best_vl_ep,
            track_best=False,
        )

        torch.save({
            "state_dict": test_res["locked_state_dict"],
            "epoch": best_dev_ep,
            "stats": train_mod._to_cpu_tree(merged_stats),
            "metrics": train_mod._to_json_safe(test_res["locked_metrics"]),
            "config": cfg_s2,
        }, sdir / "final_test.pt")
        torch.save({
            "state_dict": test_res["last_state_dict"],
            "epoch": epochs,
            "stats": train_mod._to_cpu_tree(merged_stats),
            "metrics": train_mod._to_json_safe(test_res["last_metrics"]),
            "config": cfg_s2,
        }, sdir / "test_last.pt")
        _save_eval_npz(sdir / "stage2_test_last.npz", test_res["last_eval"])

        metrics_payload = {
            "config": cfg_s2,
            "stage1_dev_last": {"epoch": epochs, **dev_res["last_metrics"]},
            "stage1_test_last": {"epoch": epochs, **s1_te_metrics},
            "best_dev": {"epoch": best_dev_ep, **dev_res["best_metrics"]},
            "best_dev_val_loss": {"epoch": best_vl_ep, **dev_res["best_val_loss_metrics"]},
            "test_at_best_dev_ep": {"epoch": best_dev_ep, **test_res["locked_metrics"]},
            "test_at_best_val_loss_ep": {"epoch": best_vl_ep, **test_res["locked_val_loss_metrics"]},
            "test_last": {"epoch": epochs, **test_res["last_metrics"]},
        }
        with open(sdir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(train_mod._to_json_safe(metrics_payload), f, indent=2, ensure_ascii=False)
        print(f"  [Main Done] {train_mod._fmt_eval_metrics(test_res['last_metrics'], train_mod.TASK_TYPE)} ({time.time() - t0:.1f}s)")

    if run_cv_conformal and (not (sdir / "cv_conformal.npz").is_file() or force):
        t_cv = time.time()
        folds = build_stratified_5fold_splits(train_dev_subs, train_mod.TASK_TYPE, n_splits=5, split_seed=split_seed)
        test_idx = list(range(len(test_subs)))
        test_pids = [str(rec["pid"]) for rec in test_subs]
        test_y_true = np.asarray([float(rec["y"]) for rec in test_subs], dtype=np.float32)

        cal_fold_ids_l, cal_pids_l, cal_y_l, cal_mu_l, cal_std_l, cal_sig_l, cal_pr_l = [], [], [], [], [], [], []
        cal_ytgt_folds = []
        te_mu_folds, te_std_folds, te_sig_folds, te_pr_folds = [], [], [], []

        for k, (tr_k, cal_k) in enumerate(folds):
            f_stats = dataset_mod.compute_fold_stats(train_dev_subs, tr_k, clip_z=clip_z, mods=active_mods, d_lat=16)
            cal_ytgt_folds.append(float(f_stats["target"]["std"]))
            f_res = _train_baseline_stage(
                baseline, dataset_mod, train_mod, train_dev_subs, tr_k, train_dev_subs, cal_k,
                f_stats, active_mods, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
                int(train_mod.NUM_THRESHOLDS), float(train_mod.CUTOFF), seed, epochs, batch_size, lr,
                weight_decay, eta_min, grad_clip, clip_z, feat_dropout, device,
                track_best=False,
            )
            dims_k = {m: int(f_stats[m]["out_dim"]) for m in active_mods}
            f_model = build_baseline_model(
                baseline, dims_k, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
                int(train_mod.NUM_THRESHOLDS), feat_dropout=feat_dropout,
            ).to(device)
            f_model.load_state_dict(f_res["last_state_dict"])
            te_loader = dataset_mod.build_dataloader(
                test_subs, test_idx, stats=f_stats, clip_z=clip_z, batch_size=batch_size,
                shuffle=False, drop_last=False, mods=active_mods,
            )
            _, te_bundle = evaluate_baseline_loader(
                f_model, te_loader, active_mods, train_mod, train_mod.TASK_TYPE, float(train_mod.CUTOFF), device
            )
            cal_b = f_res["last_eval"]
            cal_fold_ids_l.append(np.full(len(cal_k), k, dtype=np.int64))
            cal_pids_l.extend(cal_b["pids"])
            cal_y_l.append(cal_b["labels"].numpy().astype(np.float32))
            cal_mu_l.append(cal_b["preds"].numpy().astype(np.float32))
            cal_std_l.append(cal_b["std_pred"].numpy().astype(np.float32))
            cal_sig_l.append(cal_b["sigma_total"].numpy().astype(np.float32))
            cal_pr_l.append(cal_b["probs"].numpy().astype(np.float32))

            te_mu_folds.append(te_bundle["preds"].numpy().astype(np.float32))
            te_std_folds.append(te_bundle["std_pred"].numpy().astype(np.float32))
            te_sig_folds.append(te_bundle["sigma_total"].numpy().astype(np.float32))
            te_pr_folds.append(te_bundle["probs"].numpy().astype(np.float32))

        np.savez(
            sdir / "cv_conformal.npz",
            cal_fold_ids=np.concatenate(cal_fold_ids_l, axis=0),
            cal_pids=np.asarray(cal_pids_l, dtype=str),
            cal_y_true=np.concatenate(cal_y_l, axis=0),
            cal_y_pred=np.concatenate(cal_mu_l, axis=0),
            cal_y_std_pred=np.concatenate(cal_std_l, axis=0),
            cal_sigma_total=np.concatenate(cal_sig_l, axis=0),
            cal_y_std_target=np.asarray(cal_ytgt_folds, dtype=np.float32),
            cal_probs=np.concatenate(cal_pr_l, axis=0),
            test_y_true=test_y_true,
            test_pids=np.asarray(test_pids, dtype=str),
            test_y_pred_folds=np.stack(te_mu_folds, axis=0),
            test_y_std_pred_folds=np.stack(te_std_folds, axis=0),
            test_sigma_total_folds=np.stack(te_sig_folds, axis=0),
            test_probs_folds=np.stack(te_pr_folds, axis=0),
        )
        print(f"  [CV+ Done] Saved {sdir / 'cv_conformal.npz'} ({time.time() - t_cv:.1f}s)")


def run_cmdc_baseline(
    baseline: str,
    seed: int,
    out_dir: Path,
    data_root: Optional[Path],
    run_nested_cal: bool,
    device: str,
    force: bool,
) -> None:
    sdir = out_dir / "baselines" / "cmdc" / baseline / f"seed{seed}"
    main_done, nest_done = _is_valid_baseline_dir(sdir, "cmdc", require_conformal=run_nested_cal)
    if main_done and nest_done and not force:
        print(f"[SKIP] baseline={baseline} | cmdc | seed={seed} (outputs already exist & verified)")
        return

    dataset_mod, train_mod = _load_ds_modules("cmdc")
    cache_dir = (data_root / "cmdc") if data_root is not None else train_mod.DATA_CACHE_DIR
    split_csv_dir = train_mod.SPLIT_CSV_DIR
    subs = dataset_mod.load_cmdc_data(
        str(cache_dir),
        str(split_csv_dir) if split_csv_dir is not None else None,
        turns_subdir=train_mod.TURNS_SUBDIR,
    )
    folds = train_mod.build_cmdc_cv_folds(subs, num_folds=5, split_mode="official", split_seed=42, split_csv_dir=split_csv_dir)
    active_mods = tuple(train_mod.MODS)

    epochs = 1 if baseline == "ridge" else 100
    batch_size = 16
    lr = 1e-3
    weight_decay = 0.02
    eta_min = 5e-5
    grad_clip = 2.0
    clip_z = 5.0
    feat_dropout = 0.45

    sdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if not main_done or force:
        print(f"\n[Baseline CMDC] {baseline} | seed={seed} | N={len(subs)}")
        pooled_p, pooled_pr, pooled_lg, pooled_st, pooled_sg, pooled_yt = [], [], [], [], [], []
        pooled_va, pooled_vd, pooled_q05, pooled_q95, pooled_ws, pooled_y = [], [], [], [], [], []
        pooled_fids, pooled_pids, pooled_hvis, pooled_mdd = [], [], [], []
        fold_last_metrics = []

        ref_taus, ref_delta_tau = None, None

        for fold_id, (tr_idx, te_idx) in enumerate(folds, start=1):
            fold_stats = dataset_mod.compute_fold_stats(subs, tr_idx, clip_z=clip_z, mods=active_mods, d_lat=16)
            dims_f = {m: int(fold_stats[m]["out_dim"]) for m in active_mods}
            cfg_f = _make_ckpt_cfg("cmdc", baseline, active_mods, dims_f, train_mod, seed, epochs, batch_size, lr, weight_decay, feat_dropout, clip_z)

            f_res = _train_baseline_stage(
                baseline, dataset_mod, train_mod, subs, tr_idx, subs, te_idx,
                fold_stats, active_mods, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
                int(train_mod.NUM_THRESHOLDS), float(train_mod.CUTOFF), seed, epochs, batch_size, lr,
                weight_decay, eta_min, grad_clip, clip_z, feat_dropout, device,
                track_best=False,
            )
            le = f_res["last_eval"]
            if ref_taus is None:
                tmp_m = build_baseline_model(baseline, dims_f, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX), int(train_mod.NUM_THRESHOLDS))
                ref_taus = tmp_m.taus.clone()
                ref_delta_tau = float(tmp_m.delta_tau)

            pooled_p.append(le["preds"])
            pooled_pr.append(le["probs"])
            pooled_lg.append(le["logits"])
            pooled_st.append(le["std_pred"])
            pooled_sg.append(le["sigma_total"])
            pooled_yt.append(np.full(len(te_idx), float(le["y_std_target"]), dtype=np.float32))
            pooled_va.append(le["var_alea"])
            pooled_vd.append(le["var_disagree"])
            pooled_q05.append(le["q05"])
            pooled_q95.append(le["q95"])
            pooled_ws.append(le["w_sub"])
            pooled_y.append(le["labels"])
            pooled_fids.extend([int(fold_id)] * len(te_idx))
            pooled_pids.extend([str(subs[i]["pid"]) for i in te_idx])
            pooled_hvis.extend([bool(subs[i]["has_visual"]) for i in te_idx])
            pooled_mdd.extend([float(subs[i]["mdd_binary"]) for i in te_idx])

            fold_last_metrics.append({"fold": fold_id, "epoch": epochs, **f_res["last_metrics"]})

            torch.save({
                "fold": fold_id,
                "train_pids": [subs[i]["pid"] for i in tr_idx],
                "test_pids": [subs[i]["pid"] for i in te_idx],
                "state_dict": f_res["last_state_dict"],
                "epoch": epochs,
                "stats": train_mod._to_cpu_tree(fold_stats),
                "metrics": train_mod._to_json_safe(f_res["last_metrics"]),
                "config": cfg_f,
            }, sdir / f"fold{fold_id}_last.pt")

        preds_all = torch.cat(pooled_p, dim=0)
        probs_all = torch.cat(pooled_pr, dim=0)
        logits_all = torch.cat(pooled_lg, dim=0)
        std_all = torch.cat(pooled_st, dim=0)
        sig_all = torch.cat(pooled_sg, dim=0)
        yt_per = np.concatenate(pooled_yt, axis=0)
        va_all = torch.cat(pooled_va, dim=0)
        vd_all = torch.cat(pooled_vd, dim=0)
        q05_all = torch.cat(pooled_q05, dim=0)
        q95_all = torch.cat(pooled_q95, dim=0)
        ws_all = torch.cat(pooled_ws, dim=0)
        y_all = torch.cat(pooled_y, dim=0)
        zeros_all = torch.zeros_like(preds_all)

        np.savez(
            sdir / "oof_test_last.npz",
            fold_ids=np.asarray(pooled_fids, dtype=np.int64),
            has_visual=np.asarray(pooled_hvis, dtype=bool),
            mdd_binary=np.asarray(pooled_mdd, dtype=np.float32),
            pids=np.asarray(pooled_pids, dtype=str),
            y_true=y_all.numpy(),
            y_pred=preds_all.numpy(),
            probs=probs_all.numpy(),
            logits=logits_all.numpy(),
            y_std_pred=std_all.numpy(),
            sigma_total=sig_all.numpy(),
            y_std_target=np.asarray(float(yt_per.mean()), dtype=np.float32),
            y_std_target_per_sample=yt_per,
            var_alea=va_all.numpy(),
            var_disagree=vd_all.numpy(),
            q05=q05_all.numpy(),
            q95=q95_all.numpy(),
            w_sub=ws_all.numpy(),
            w_sub_lat=ws_all.numpy(),
            syn_ratio=zeros_all.numpy(),
            delta_syn_abs=zeros_all.numpy(),
        )

        fold_last_ms = train_mod._aggregate_fold_metrics(fold_last_metrics)
        pooled_metrics = train_mod.compute_metrics(
            preds=preds_all, labels=y_all, cutoff=float(train_mod.CUTOFF), task_type="regression",
            probs=probs_all, y_std_pred=std_all, q05=q05_all, q95=q95_all, taus=ref_taus, delta_tau=ref_delta_tau,
        )
        metrics_payload = {
            "config": cfg_f,
            "fold_last_mean_std": fold_last_ms,
            "fold_last_per_fold": fold_last_metrics,
            "pooled_test_last": pooled_metrics,
        }
        with open(sdir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(train_mod._to_json_safe(metrics_payload), f, indent=2, ensure_ascii=False)
        print(f"  [CMDC Main Done] {train_mod._fmt_eval_metrics(pooled_metrics, 'regression')} ({time.time() - t0:.1f}s)")

    if run_nested_cal and (not (sdir / "nested_conformal.npz").is_file() or force):
        t_nc = time.time()
        cal_of, cal_if, cal_pids, cal_y, cal_mu, cal_pr, cal_lg, cal_st, cal_sg, cal_yt = (
            [], [], [], [], [], [], [], [], [], []
        )
        te_of, te_pids, te_y = [], [], []
        te_in_mu, te_in_pr, te_in_lg, te_in_st, te_in_sg, te_in_yt = [], [], [], [], [], []

        for fold_id, (tr_idx, te_idx) in enumerate(folds, start=1):
            inner_folds = train_mod._build_inner_4fold_splits(subs, tr_idx, te_idx, num_inner=4, seed=42 + fold_id)
            in_mu_l, in_pr_l, in_lg_l, in_st_l, in_sg_l, in_yt_l = [], [], [], [], [], []
            for inner_id, (in_tr, in_cal) in enumerate(inner_folds, start=1):
                in_stats = dataset_mod.compute_fold_stats(subs, in_tr, clip_z=clip_z, mods=active_mods, d_lat=16)
                in_res = _train_baseline_stage(
                    baseline, dataset_mod, train_mod, subs, in_tr, subs, in_cal,
                    in_stats, active_mods, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
                    int(train_mod.NUM_THRESHOLDS), float(train_mod.CUTOFF), seed, epochs, batch_size, lr,
                    weight_decay, eta_min, grad_clip, clip_z, feat_dropout, device,
                    track_best=False,
                )
                cb = in_res["last_eval"]
                n_c = int(cb["labels"].numel())
                cal_of.append(np.full(n_c, fold_id, dtype=np.int64))
                cal_if.append(np.full(n_c, inner_id, dtype=np.int64))
                cal_pids.extend(cb["pids"])
                cal_y.append(cb["labels"].numpy())
                cal_mu.append(cb["preds"].numpy())
                cal_pr.append(cb["probs"].numpy())
                cal_lg.append(cb["logits"].numpy())
                cal_st.append(cb["std_pred"].numpy())
                cal_sg.append(cb["sigma_total"].numpy())
                cal_yt.append(np.full(n_c, float(cb["y_std_target"]), dtype=np.float32))

                dims_in = {m: int(in_stats[m]["out_dim"]) for m in active_mods}
                in_m = build_baseline_model(
                    baseline, dims_in, train_mod.TASK_TYPE, float(train_mod.Y_MIN), float(train_mod.Y_MAX),
                    int(train_mod.NUM_THRESHOLDS), feat_dropout=feat_dropout,
                ).to(device)
                in_m.load_state_dict(in_res["last_state_dict"])
                te_ldr = dataset_mod.build_dataloader(
                    subs, te_idx, stats=in_stats, clip_z=clip_z, batch_size=batch_size,
                    shuffle=False, drop_last=False, mods=active_mods,
                )
                _, tb = evaluate_baseline_loader(
                    in_m, te_ldr, active_mods, train_mod, train_mod.TASK_TYPE, float(train_mod.CUTOFF), device
                )
                n_t = int(tb["labels"].numel())
                in_mu_l.append(tb["preds"].numpy())
                in_pr_l.append(tb["probs"].numpy())
                in_lg_l.append(tb["logits"].numpy())
                in_st_l.append(tb["std_pred"].numpy())
                in_sg_l.append(tb["sigma_total"].numpy())
                in_yt_l.append(np.full(n_t, float(tb["y_std_target"]), dtype=np.float32))

            te_of.append(np.full(len(te_idx), fold_id, dtype=np.int64))
            te_pids.extend([str(subs[i]["pid"]) for i in te_idx])
            te_y.append(np.asarray([float(subs[i]["y"]) for i in te_idx], dtype=np.float32))
            te_in_mu.append(np.stack(in_mu_l, axis=1))
            te_in_pr.append(np.stack(in_pr_l, axis=1))
            te_in_lg.append(np.stack(in_lg_l, axis=1))
            te_in_st.append(np.stack(in_st_l, axis=1))
            te_in_sg.append(np.stack(in_sg_l, axis=1))
            te_in_yt.append(np.stack(in_yt_l, axis=1))

        te_mu_cat = np.concatenate(te_in_mu, axis=0)
        te_pr_cat = np.concatenate(te_in_pr, axis=0)
        te_lg_cat = np.concatenate(te_in_lg, axis=0)
        te_st_cat = np.concatenate(te_in_st, axis=0)
        te_sg_cat = np.concatenate(te_in_sg, axis=0)
        te_yt_cat = np.concatenate(te_in_yt, axis=0)

        np.savez(
            sdir / "nested_conformal.npz",
            cal_outer_fold=np.concatenate(cal_of, axis=0),
            cal_inner_fold=np.concatenate(cal_if, axis=0),
            cal_pids=np.asarray(cal_pids, dtype=str),
            cal_y_true=np.concatenate(cal_y, axis=0),
            cal_y_pred=np.concatenate(cal_mu, axis=0),
            cal_probs=np.concatenate(cal_pr, axis=0),
            cal_logits=np.concatenate(cal_lg, axis=0),
            cal_y_std_pred=np.concatenate(cal_st, axis=0),
            cal_sigma_total=np.concatenate(cal_sg, axis=0),
            cal_y_std_target=np.concatenate(cal_yt, axis=0),
            test_outer_fold=np.concatenate(te_of, axis=0),
            test_pids=np.asarray(te_pids, dtype=str),
            test_y_true=np.concatenate(te_y, axis=0),
            test_inner_y_pred=te_mu_cat,
            test_inner_probs=te_pr_cat,
            test_inner_logits=te_lg_cat,
            test_inner_y_std_pred=te_st_cat,
            test_inner_sigma_total=te_sg_cat,
            test_inner_y_std_target=te_yt_cat,
            pids=np.asarray(te_pids, dtype=str),
            y_true=np.concatenate(te_y, axis=0),
            y_pred=te_mu_cat.mean(axis=1),
            probs=te_pr_cat.mean(axis=1),
            logits=te_lg_cat.mean(axis=1),
            y_std_pred=te_st_cat.mean(axis=1),
            sigma_total=te_sg_cat.mean(axis=1),
            y_std_target=np.asarray(float(te_yt_cat.mean()), dtype=np.float32),
        )
        print(f"  [CMDC Nested Done] Saved {sdir / 'nested_conformal.npz'} ({time.time() - t_nc:.1f}s)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 6 Fair Multimodal UQ Baselines ()")
    parser.add_argument("--datasets", type=str, default="daic_woz,e_daic,cmdc,d_vlog")
    parser.add_argument("--baselines", type=str, default="ridge,concat_mlp,late_softmax,mult_attn,deep_ensemble,mc_dropout")
    parser.add_argument("--seeds", type=str, default="42,1024,2024,3407,7777")
    parser.add_argument("--out_dir", type=str, default="outputs_v40_final")
    parser.add_argument("--reuse_from", type=str, default=None, help="Optional  baselines dir to reuse verified outputs from (e.g. outputs_v34_final/baselines)")
    parser.add_argument("--reuse_mode", type=str, default="copy", choices=["copy", "symlink"])
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run_cv_conformal", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    baselines = [x.strip() for x in args.baselines.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    for ds in datasets:
        if ds not in DATASETS:
            raise ValueError(f"Unsupported dataset {ds!r}")
    for b in baselines:
        if b not in BASELINE_NAMES:
            raise ValueError(f"Unsupported baseline {b!r}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    reuse_from: Optional[Path] = None
    if args.reuse_from:
        reuse_from = Path(args.reuse_from)
        if not reuse_from.is_absolute():
            reuse_from = PROJECT_ROOT / reuse_from
    data_root = Path(args.data_root) if args.data_root is not None else None
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    for ds in datasets:
        for baseline in baselines:
            for seed in seeds:
                require_conf = True if ds == "cmdc" else bool(args.run_cv_conformal)
                if _try_reuse_baseline(
                    ds=ds,
                    baseline=baseline,
                    seed=seed,
                    out_dir=out_dir,
                    reuse_from=reuse_from,
                    reuse_mode=str(args.reuse_mode),
                    require_conformal=require_conf,
                    force=bool(args.force),
                ):
                    continue
                if ds == "cmdc":
                    run_cmdc_baseline(
                        baseline=baseline,
                        seed=seed,
                        out_dir=out_dir,
                        data_root=data_root,
                        run_nested_cal=True,
                        device=device,
                        force=bool(args.force),
                    )
                else:
                    run_two_stage_baseline(
                        ds=ds,
                        baseline=baseline,
                        seed=seed,
                        out_dir=out_dir,
                        data_root=data_root,
                        run_cv_conformal=bool(args.run_cv_conformal),
                        split_seed=int(args.split_seed),
                        device=device,
                        force=bool(args.force),
                    )


if __name__ == "__main__":
    main()
