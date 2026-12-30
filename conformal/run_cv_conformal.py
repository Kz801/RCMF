import argparse
import copy
import importlib.util
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_DATASETS: Tuple[str, ...] = ("daic_woz", "e_daic", "d_vlog")
ALLOWED_VARIANTS: Tuple[str, ...] = (
    "full",
    "no_rel",
    "no_corr",
    "no_upool",
    "plus_ccc",
    "plus_synergy",
    "no_synergy",
)


VARIANT_SPECS: Dict[str, Tuple[str, bool, bool]] = {
    "full": ("none", False, False),
    "no_rel": ("no_rel", False, False),
    "no_corr": ("no_corr", False, False),
    "no_upool": ("no_upool", False, False),
    "plus_ccc": ("none", True, False),
    "plus_synergy": ("plus_synergy", False, True),
    "no_synergy": ("no_synergy", False, False),
}

REQUIRED_CV_NPZ_KEYS: Tuple[str, ...] = (
    "cal_fold_ids",
    "cal_pids",
    "cal_y_true",
    "cal_y_pred",
    "cal_y_std_pred",
    "cal_sigma_total",
    "cal_y_std_target",
    "cal_probs",
    "test_y_true",
    "test_pids",
    "test_y_pred_folds",
    "test_y_std_pred_folds",
    "test_sigma_total_folds",
    "test_probs_folds",
)


def _is_valid_cv_npz(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with np.load(path, allow_pickle=False) as nz:
            for k in REQUIRED_CV_NPZ_KEYS:
                if k not in nz.files:
                    return False
            if int(nz["cal_y_true"].size) == 0 or int(nz["test_y_true"].size) == 0:
                return False
            if int(nz["test_y_pred_folds"].shape[0]) != 5:
                return False
            for k in ("cal_y_pred", "cal_y_std_pred", "test_y_pred_folds", "test_y_std_pred_folds"):
                if not np.all(np.isfinite(nz[k])):
                    return False
        return True
    except Exception:
        return False

DATASET_LOADER_FN: Dict[str, str] = {
    "daic_woz": "load_daic_woz_data",
    "e_daic": "load_e_daic_data",
    "d_vlog": "load_dvlog_data",
}


def _load_ds_modules(ds: str) -> Tuple[Any, Any, Any]:
    ds_dir = (PROJECT_ROOT / ds).resolve()
    other_ds_dirs = {
        str((PROJECT_ROOT / d).resolve())
        for d in ("daic_woz", "e_daic", "cmdc", "d_vlog")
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
    model_mod = _imp("model", ds_dir / "model.py")
    train_mod = _imp("train", ds_dir / "train.py")
    return dataset_mod, model_mod, train_mod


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
    folds: List[Tuple[List[int], List[int]]] = []
    for f_idx in range(n_splits):
        te_set = set(fold_tests[f_idx])
        te_idx = sorted(te_set)
        tr_idx = [i for i in range(n_total) if i not in te_set]
        folds.append((tr_idx, te_idx))
    return folds


def build_stratified_5fold_splits(
    train_dev_subs: List[dict],
    task_type: str,
    n_splits: int = 5,
    split_seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:

    n_total = len(train_dev_subs)
    if n_total < n_splits:
        raise ValueError(f"Train+Dev subject count ({n_total}) < n_splits ({n_splits}).")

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
        folds = [
            (tr_arr.tolist(), te_arr.tolist())
            for tr_arr, te_arr in skf.split(np.zeros(n_total), np.asarray(strata))
        ]
    except Exception:
        folds = _stratified_kfold_fallback(strata, n_splits=n_splits, seed=int(split_seed))

    seen_cal: List[int] = []
    for k, (tr_idx, cal_idx) in enumerate(folds):
        assert set(tr_idx).isdisjoint(set(cal_idx)), f"Fold {k} Train/Cal overlap detected!"
        assert len(tr_idx) + len(cal_idx) == n_total, f"Fold {k} split size mismatch!"
        seen_cal.extend(cal_idx)
    assert len(seen_cal) == n_total and set(seen_cal) == set(range(n_total)), "5-fold CV must cover all Train+Dev once."
    return folds


def _parse_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _parse_seed_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def run_one_cv_conformal(
    ds: str,
    variant: str,
    seed: int,
    out_dir: Path,
    data_root: Optional[Path],
    ccc_weight_plus: float,
    split_seed: int,
    device: str,
    force: bool,
) -> None:
    target_path = out_dir / "cv_conformal" / ds / variant / f"seed{seed}" / "cv_conformal.npz"
    if _is_valid_cv_npz(target_path) and not force:
        print(f"[SKIP] {ds} | {variant} | seed={seed} -> {target_path} already exists and passed integrity check")
        return

    dataset_mod, model_mod, train_mod = _load_ds_modules(ds)
    cache_dir = (data_root / ds) if data_root is not None else train_mod.DATA_CACHE_DIR
    split_csv_dir = train_mod.SPLIT_CSV_DIR
    loader_fn = getattr(dataset_mod, DATASET_LOADER_FN[ds])

    train_dev_subs, test_subs = loader_fn(
        str(cache_dir),
        str(split_csv_dir) if split_csv_dir is not None else None,
        turns_subdir=train_mod.TURNS_SUBDIR,
    )
    if not train_dev_subs:
        raise RuntimeError(f"Empty Train+Dev split for {ds} at {cache_dir}")
    if not test_subs:
        raise RuntimeError(f"Empty Test split for {ds} at {cache_dir}")

    ablation_name, use_ccc, use_synergy = VARIANT_SPECS[variant]
    ccc_weight = float(ccc_weight_plus) if use_ccc else 0.0
    active_mods = tuple(train_mod.MODS)
    is_multimodal = len(active_mods) > 1

    folds = build_stratified_5fold_splits(
        train_dev_subs=train_dev_subs,
        task_type=train_mod.TASK_TYPE,
        n_splits=5,
        split_seed=split_seed,
    )

    test_idx = list(range(len(test_subs)))
    test_pids = [str(rec["pid"]) for rec in test_subs]
    test_y_true = np.asarray([float(rec["y"]) for rec in test_subs], dtype=np.float32)

    cal_fold_ids_list: List[np.ndarray] = []
    cal_pids_list: List[str] = []
    cal_y_true_list: List[np.ndarray] = []
    cal_y_pred_list: List[np.ndarray] = []
    cal_y_std_pred_list: List[np.ndarray] = []
    cal_sigma_total_list: List[np.ndarray] = []
    cal_y_std_target_folds: List[float] = []
    cal_probs_list: List[np.ndarray] = []

    test_y_pred_folds: List[np.ndarray] = []
    test_y_std_pred_folds: List[np.ndarray] = []
    test_sigma_total_folds: List[np.ndarray] = []
    test_probs_folds: List[np.ndarray] = []

    t0 = time.time()
    print(f"\n[CV+] {ds} | variant={variant} (ablation={ablation_name}, use_synergy={use_synergy}, ccc={ccc_weight}) | seed={seed} | "
          f"N_train_dev={len(train_dev_subs)} | N_test={len(test_subs)}")

    for k, (tr_idx, cal_idx) in enumerate(folds):
        train_mod.set_seed(seed)
        fold_stats = dataset_mod.compute_fold_stats(
            train_dev_subs,
            tr_idx,
            clip_z=5.0,
            mods=active_mods,
            d_lat=16,
            allow_rbf=True,
            allow_tp=True,
        )
        cal_y_std_target_folds.append(float(fold_stats["target"]["std"]))

        cfg = train_mod.CPDMLConfig(
            cache_dir=Path(cache_dir),
            split_csv_dir=split_csv_dir,
            ckpt_dir=target_path.parent,
            mods=active_mods,
            dims={m: int(fold_stats[m]["out_dim"]) for m in active_mods},
            d_lat=16,
            feat_dropout=0.45,
            modality_dropout=0.15,
            ablation=ablation_name,
            use_synergy=use_synergy,
            seed=int(seed),
            epochs=100,
            batch_size=16,
            warmup_epochs=5,
            lr=2e-3,
            weight_decay=0.02,
            eta_min=5e-5,
            grad_clip=2.0,
            clip_z=5.0,
            uni_weight=0.1,
            prox_weight=0.1,
            ccc_weight=ccc_weight,
            device=device,
        )

        tr_loader = dataset_mod.build_dataloader(
            train_dev_subs,
            tr_idx,
            stats=fold_stats,
            clip_z=cfg.clip_z,
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=False,
            mods=active_mods,
        )
        cal_loader = dataset_mod.build_dataloader(
            train_dev_subs,
            cal_idx,
            stats=fold_stats,
            clip_z=cfg.clip_z,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
            mods=active_mods,
        )
        test_loader = dataset_mod.build_dataloader(
            test_subs,
            test_idx,
            stats=fold_stats,
            clip_z=cfg.clip_z,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
            mods=active_mods,
        )

        model = model_mod.CPDMLNet(
            dims=cfg.dims,
            d_lat=cfg.d_lat,
            feat_dropout=cfg.feat_dropout,
            modality_dropout=cfg.modality_dropout if is_multimodal else 0.0,
            task_type=cfg.task_type,
            y_min=cfg.y_min,
            y_max=cfg.y_max,
            num_thresholds=cfg.num_thresholds,
            cvar_alpha=cfg.cvar_alpha,
            ablation=cfg.ablation,
            use_synergy=cfg.use_synergy,
        ).to(device)

        criterion = model_mod.CPDMLLoss(
            uni_weight=cfg.uni_weight,
            prox_weight=cfg.prox_weight,
            task_type=cfg.task_type,
            ccc_weight=cfg.ccc_weight,
            is_scale=cfg.is_scale,
            dl_scale=cfg.dl_scale,
        )

        y_tr_all = torch.tensor([float(train_dev_subs[i]["y"]) for i in tr_idx], device=device, dtype=torch.float32)
        tgt_stats = fold_stats.get("target", {"mean": 0.0, "std": 1.0})
        model.set_target_stats(float(tgt_stats["mean"]), float(tgt_stats["std"]))
        model.load_init_bases(fold_stats, allow_rbf=cfg.allow_rbf, allow_tp=cfg.allow_tp)
        if "tau0_prior" in fold_stats or "err_corr" in fold_stats:
            model.set_fusion_priors(fold_stats.get("tau0_prior"), fold_stats.get("err_corr"))
        elif "oos_prior" in fold_stats:
            model.set_oos_prior(fold_stats["oos_prior"])
        criterion.set_cohort_reference(y_tr_all, taus=model.ordinal_head.taus)

        optimizer = torch.optim.AdamW(model.get_optimizer_param_groups(cfg.lr, cfg.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, cfg.epochs),
            eta_min=cfg.eta_min,
        )

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            warmup_fusion = is_multimodal and (epoch <= cfg.warmup_epochs)
            if cfg.uni_schedule == "cosine" and cfg.uni_weight > 0.0:
                criterion.uni_weight = float(cfg.uni_weight) * 0.5 * (
                    1.0 + math.cos(math.pi * (epoch - 1) / max(1, cfg.epochs))
                )
            else:
                criterion.uni_weight = float(cfg.uni_weight)
            for batch_cpu in tr_loader:
                batch = {bk: bv.to(device) if torch.is_tensor(bv) else bv for bk, bv in batch_cpu.items()}
                optimizer.zero_grad()
                pred_tr, aux_tr = model(batch, active_mods=active_mods)
                loss = criterion(
                    pred_tr,
                    batch["y"],
                    aux_tr,
                    model=model,
                    sample_idx=batch.get("sample_idx", None),
                    warmup_fusion=warmup_fusion,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
            scheduler.step()


        cal_metrics, cal_bundle = train_mod.evaluate_loader(model, cal_loader, active_mods, cfg, device)
        test_metrics, test_bundle = train_mod.evaluate_loader(model, test_loader, active_mods, cfg, device)

        n_cal_k = len(cal_idx)
        cal_fold_ids_list.append(np.full(n_cal_k, k, dtype=np.int64))
        cal_pids_list.extend(cal_bundle["pids"])
        cal_y_true_list.append(cal_bundle["labels"].numpy().astype(np.float32))
        cal_y_pred_list.append(cal_bundle["preds"].numpy().astype(np.float32))
        cal_y_std_pred_list.append(cal_bundle["std_pred"].numpy().astype(np.float32))
        cal_sigma_total_list.append(cal_bundle["sigma_total"].numpy().astype(np.float32))
        cal_probs_list.append(cal_bundle["probs"].numpy().astype(np.float32))

        test_y_pred_folds.append(test_bundle["preds"].numpy().astype(np.float32))
        test_y_std_pred_folds.append(test_bundle["std_pred"].numpy().astype(np.float32))
        test_sigma_total_folds.append(test_bundle["sigma_total"].numpy().astype(np.float32))
        test_probs_folds.append(test_bundle["probs"].numpy().astype(np.float32))

        if train_mod.TASK_TYPE == "binary":
            print(
                f"  Fold {k}/4 (n_tr={len(tr_idx)}, n_cal={n_cal_k}) | "
                f"Cal AUC={cal_metrics['auc']:.4f} NLL={cal_metrics['nll']:.4f} | "
                f"Test AUC={test_metrics['auc']:.4f} NLL={test_metrics['nll']:.4f}"
            )
        else:
            print(
                f"  Fold {k}/4 (n_tr={len(tr_idx)}, n_cal={n_cal_k}) | "
                f"Cal CCC={cal_metrics['ccc']:.4f} CRPS={cal_metrics['crps']:.4f} | "
                f"Test CCC={test_metrics['ccc']:.4f} CRPS={test_metrics['crps']:.4f}"
            )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cal_fold_ids": np.concatenate(cal_fold_ids_list, axis=0),
        "cal_pids": np.asarray(cal_pids_list, dtype=str),
        "cal_y_true": np.concatenate(cal_y_true_list, axis=0),
        "cal_y_pred": np.concatenate(cal_y_pred_list, axis=0),
        "cal_y_std_pred": np.concatenate(cal_y_std_pred_list, axis=0),
        "cal_sigma_total": np.concatenate(cal_sigma_total_list, axis=0),
        "cal_y_std_target": np.asarray(cal_y_std_target_folds, dtype=np.float32),
        "cal_probs": np.concatenate(cal_probs_list, axis=0),
        "test_y_true": test_y_true,
        "test_pids": np.asarray(test_pids, dtype=str),
        "test_y_pred_folds": np.stack(test_y_pred_folds, axis=0),
        "test_y_std_pred_folds": np.stack(test_y_std_pred_folds, axis=0),
        "test_sigma_total_folds": np.stack(test_sigma_total_folds, axis=0),
        "test_probs_folds": np.stack(test_probs_folds, axis=0),
    }
    np.savez(target_path, **payload)
    print(f"[SAVED] {target_path} ({time.time() - t0:.1f}s)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RCMF  5-Fold Cross-Conformal (CV+) Runner")
    parser.add_argument("--datasets", type=str, default="daic_woz,e_daic,d_vlog")
    parser.add_argument("--variants", type=str, default="full,no_rel,no_corr,no_upool,plus_ccc")
    parser.add_argument("--seeds", type=str, default="42,1024,2024,3407,7777")
    parser.add_argument("--out_dir", type=str, default="outputs_v40_final")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--ccc_weight_plus", type=float, default=0.5)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = _parse_csv_list(args.datasets)
    variants = _parse_csv_list(args.variants)
    seeds = _parse_seed_list(args.seeds)

    for ds in datasets:
        if ds not in ALLOWED_DATASETS:
            raise ValueError(f"Unsupported dataset {ds!r}; expected subset of {ALLOWED_DATASETS}")
    for v in variants:
        if v not in ALLOWED_VARIANTS:
            raise ValueError(f"Unsupported variant {v!r}; expected subset of {ALLOWED_VARIANTS}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    data_root = Path(args.data_root) if args.data_root is not None else None
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    for ds in datasets:
        for variant in variants:
            if ds == "d_vlog" and variant == "plus_ccc":
                continue
            for seed in seeds:
                run_one_cv_conformal(
                    ds=ds,
                    variant=variant,
                    seed=seed,
                    out_dir=out_dir,
                    data_root=data_root,
                    ccc_weight_plus=float(args.ccc_weight_plus),
                    split_seed=int(args.split_seed),
                    device=device,
                    force=bool(args.force),
                )


if __name__ == "__main__":
    main()
