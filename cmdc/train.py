import argparse
import copy
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from dataset import (
    build_dataloader,
    compute_fold_stats,
    load_cmdc_data,
    load_official_5fold_splits,
    normalize_cmdc_pid,
    resolve_official_split_xlsx,
)
from model import CPDMLLoss, CPDMLNet, normalize_ablation


DATASET_NAME = "CMDC"
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "cmdc"
SPLIT_CSV_DIR: Optional[Path] = PROJECT_ROOT / "raw_data" / "CMDC"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cmdc"
TURNS_SUBDIR = "pt_cache_turns_clean"
MODS: Tuple[str, ...] = ("text", "audio", "visual")
TASK_TYPE = "regression"
Y_MIN = 0.0
Y_MAX = 27.0
NUM_THRESHOLDS = 27
CUTOFF = 10.0


D_LAT = 16
CVAR_ALPHA = 0.75
WARMUP_EPOCHS = 5
ETA_MIN = 5e-5
GRAD_CLIP = 2.0
CLIP_Z = 5.0
UNI_WEIGHT = 0.1
PROX_WEIGHT = 0.2
IS_SCALE = 3.0
DL_SCALE = 3.0
UNI_SCHEDULE = "cosine"
ALLOW_RBF = True
ALLOW_TP = True
NUM_FOLDS = 5
SPLIT_SEED = 42


@dataclass
class CPDMLConfig:


    dataset_name: str = DATASET_NAME
    cache_dir: Path = DATA_CACHE_DIR
    split_csv_dir: Optional[Path] = SPLIT_CSV_DIR
    ckpt_dir: Optional[Path] = OUTPUT_DIR
    turns_subdir: str = TURNS_SUBDIR
    mods: Tuple[str, ...] = MODS
    task_type: str = TASK_TYPE
    y_min: float = Y_MIN
    y_max: float = Y_MAX
    num_thresholds: int = NUM_THRESHOLDS
    cutoff: float = CUTOFF

    dims: Optional[Dict[str, int]] = None
    d_lat: int = D_LAT
    cvar_alpha: float = CVAR_ALPHA
    feat_dropout: float = 0.45
    modality_dropout: float = 0.15
    ablation: str = "none"
    use_synergy: bool = False
    freeze_tau_net: bool = False
    freeze_delta_L: bool = False

    num_folds: int = NUM_FOLDS
    split_mode: str = "official"
    split_seed: int = SPLIT_SEED

    seed: int = 42
    epochs: int = 100
    batch_size: int = 16
    warmup_epochs: int = WARMUP_EPOCHS
    lr: float = 2e-3
    weight_decay: float = 0.02
    eta_min: float = ETA_MIN
    grad_clip: float = GRAD_CLIP
    clip_z: float = CLIP_Z
    uni_weight: float = UNI_WEIGHT
    prox_weight: float = PROX_WEIGHT
    ccc_weight: float = 0.0
    is_scale: float = IS_SCALE
    dl_scale: float = DL_SCALE
    uni_schedule: str = UNI_SCHEDULE
    allow_rbf: bool = ALLOW_RBF
    allow_tp: bool = ALLOW_TP
    select_metric: str = "proper"
    save_nested_cal: bool = False
    device: str = "cuda"

    def __post_init__(self) -> None:
        self.ablation = normalize_ablation(self.ablation)
        if self.ablation == "no_synergy":
            self.use_synergy = False
        elif self.ablation == "plus_synergy":
            self.use_synergy = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _move_batch(batch: dict, device: str) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _to_cpu_tree(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    return obj


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if torch.is_tensor(obj):
        return _to_json_safe(obj.detach().cpu().numpy())
    return obj


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty_like(sorted_x, dtype=np.float64)
    i = 0
    n = len(sorted_x)
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    return orig_ranks


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) != len(a):
        return 0.0
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ra_c = ra - ra.mean()
    rb_c = rb - rb.mean()
    denom = float(np.sqrt((ra_c ** 2).sum() * (rb_c ** 2).sum()))
    if denom < 1e-12:
        return 0.0
    val = float((ra_c * rb_c).sum() / denom)
    return 0.0 if (math.isnan(val) or math.isinf(val)) else val


def _roc_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int(y_true_bin.sum())
    n_neg = int(len(y_true_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true_bin, y_score))
    except Exception:
        orig_ranks = _average_ranks(y_score)
        sum_pos_ranks = orig_ranks[y_true_bin == 1].sum()
        return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _clone_bundle(bundle: dict) -> dict:
    return {
        k: (v.clone() if torch.is_tensor(v) else list(v) if isinstance(v, list) else v)
        for k, v in bundle.items()
    }


def _save_eval_npz(path: Path, payload_dict: Dict[str, Any]) -> None:
    np.savez(path, **payload_dict)


def compute_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    cutoff: float,
    task_type: str,
    probs: Optional[torch.Tensor] = None,
    y_std_pred: Optional[torch.Tensor] = None,
    q05: Optional[torch.Tensor] = None,
    q95: Optional[torch.Tensor] = None,
    taus: Optional[torch.Tensor] = None,
    delta_tau: Optional[float] = None,
    logits: Optional[torch.Tensor] = None,
    delta_tau_tilde: Optional[float] = None,
) -> dict:

    preds_f = preds.detach().cpu().float().view(-1)
    labels_f = labels.detach().cpu().float().view(-1)

    has_labels = bool(labels_f.numel() > 0 and (labels_f >= 0.0).all().item())
    if not has_labels:
        nan = float("nan")
        return {
            "has_labels": False,
            "ccc": nan,
            "mae": nan,
            "rmse": nan,
            "auc": nan,
            "crps": nan,
            "picp90": nan,
            "mpiw90": nan,
            "winkler90": nan,
            "unccorr": nan,
            "val_logscore": nan,
        }

    del task_type
    y_score = preds_f.numpy().astype(np.float64)
    y_true = labels_f.numpy().astype(np.float64)

    val_logscore = float("nan")
    if logits is not None and taus is not None and delta_tau_tilde is not None:
        logits_f = logits.detach().cpu().float()
        taus_f = taus.detach().cpu().float().view(-1)
        t_k_t = (labels_f.unsqueeze(-1) >= taus_f.unsqueeze(0)).to(logits_f.dtype)
        bce_k = F.binary_cross_entropy_with_logits(logits_f, t_k_t, reduction="none")
        val_logscore = float((0.5 * float(delta_tau_tilde)) * bce_k.sum(dim=-1).mean().item())

    mae = float(torch.mean(torch.abs(preds_f - labels_f)).item())
    rmse = float(torch.sqrt(torch.mean((preds_f - labels_f) ** 2)).item())
    vx = preds_f - preds_f.mean()
    vy = labels_f - labels_f.mean()
    r = float(((vx * vy).sum() / (torch.sqrt((vx ** 2).sum() * (vy ** 2).sum()) + 1e-8)).item())
    var_p = float(preds_f.var(unbiased=False).item())
    var_y = float(labels_f.var(unbiased=False).item())
    std_p = float(preds_f.std(unbiased=False).item())
    std_y = float(labels_f.std(unbiased=False).item())
    ccc = (2.0 * r * std_p * std_y) / (
        var_p + var_y + (float(preds_f.mean().item()) - float(labels_f.mean().item())) ** 2 + 1e-8
    )
    y_bin = (y_true >= float(cutoff)).astype(np.int64)
    auc = _roc_auc(y_bin, y_score)

    nan = float("nan")
    if probs is not None and taus is not None and delta_tau is not None:
        probs_np = probs.detach().cpu().float().numpy().astype(np.float64)
        taus_np = taus.detach().cpu().float().view(-1).numpy().astype(np.float64)
        t_k = (y_true[:, None] >= taus_np[None, :]).astype(np.float64)
        crps = float(delta_tau) * float(np.mean(np.sum((probs_np - t_k) ** 2, axis=-1)))
    else:
        crps = nan

    if q05 is not None and q95 is not None:
        q05_np = q05.detach().cpu().float().view(-1).numpy().astype(np.float64)
        q95_np = q95.detach().cpu().float().view(-1).numpy().astype(np.float64)
        picp90 = float(np.mean((y_true >= q05_np) & (y_true <= q95_np)))
        mpiw90 = float(np.mean(q95_np - q05_np))
        under = np.maximum(q05_np - y_true, 0.0)
        over = np.maximum(y_true - q95_np, 0.0)
        winkler90 = float(np.mean((q95_np - q05_np) + 20.0 * under + 20.0 * over))
    else:
        picp90 = nan
        mpiw90 = nan
        winkler90 = nan

    if y_std_pred is not None:
        std_np = y_std_pred.detach().cpu().float().view(-1).numpy().astype(np.float64)
        unccorr = _spearman_corr(std_np, np.abs(y_true - y_score))
    else:
        unccorr = nan

    return {
        "has_labels": True,
        "ccc": float(ccc),
        "mae": mae,
        "rmse": rmse,
        "auc": auc,
        "crps": crps,
        "picp90": picp90,
        "mpiw90": mpiw90,
        "winkler90": winkler90,
        "unccorr": unccorr,
        "val_logscore": val_logscore,
    }


def _primary_score(metrics: dict, task_type: str, select_metric: str = "proper") -> float:
    mode = str(select_metric).strip().lower()
    if mode == "proper":
        if task_type == "binary":
            return -float(metrics.get("nll", float("nan")))
        return -float(metrics.get("crps", float("nan")))
    if mode == "val_loss":
        val_ls = float(metrics.get("val_logscore", float("nan")))
        if not math.isnan(val_ls):
            return -val_ls
        if task_type == "binary":
            return -float(metrics.get("nll", float("nan")))
        return float("nan")
    if mode == "legacy":
        if task_type == "binary":
            auc = float(metrics.get("auc", float("nan")))
            brier = float(metrics.get("brier", float("nan")))
            if math.isnan(auc) or math.isnan(brier):
                return float("nan")
            return auc - 0.15 * brier
        return float(metrics.get("ccc", float("nan")))
    raise ValueError(f"Unsupported select_metric={select_metric!r}; expected 'proper', 'legacy', or 'val_loss'.")


def _fmt_eval_metrics(metrics: dict, task_type: str = "regression") -> str:
    del task_type
    return (
        f"CCC={metrics['ccc']:.4f} MAE={metrics['mae']:.4f} "
        f"RMSE={metrics['rmse']:.4f} AUC={metrics['auc']:.4f} "
        f"CRPS={metrics['crps']:.4f} PICP90={metrics['picp90']:.4f} "
        f"MPIW90={metrics['mpiw90']:.4f} UncCorr={metrics['unccorr']:.4f}"
    )


def _fmt_epoch_line(
    split_tag: str,
    epoch: int,
    total_epochs: int,
    tr_loss: float,
    tr_metrics: dict,
    ev_name: str,
    ev_metrics: dict,
    task_type: str,
    is_best: bool,
) -> str:
    star = " *" if is_best else ""
    prefix = f"[{split_tag}]".ljust(9)
    tr_str = f"Loss={tr_loss:.4f} CCC={tr_metrics['ccc']:.4f}"
    return f"{prefix} Ep {epoch:03d}/{total_epochs:03d} | Tr {tr_str} | {ev_name} {_fmt_eval_metrics(ev_metrics, task_type)}{star}"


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


def build_cmdc_cv_folds(
    subs: List[dict],
    num_folds: int = 5,
    split_mode: str = "official",
    split_seed: int = 42,
    split_csv_dir: Optional[Path] = None,
) -> List[Tuple[List[int], List[int]]]:

    n_total = len(subs)
    if n_total < num_folds:
        raise ValueError(f"Total CMDC subjects {n_total} < num_folds {num_folds}。")

    if split_mode == "official":
        if num_folds != 5:
            raise ValueError(f"Official split mode requires 5 folds; got num_folds={num_folds}。")

        official_xlsx = resolve_official_split_xlsx(split_csv_dir)
        folds_spec = load_official_5fold_splits(official_xlsx, num_folds=num_folds)

        pid_to_idx: Dict[str, int] = {}
        for idx, rec in enumerate(subs):
            norm_pid = normalize_cmdc_pid(str(rec["pid"]))
            if norm_pid in pid_to_idx:
                raise RuntimeError(f"Duplicate normalized CMDC subject ID found: {norm_pid}")
            pid_to_idx[norm_pid] = idx

        folds: List[Tuple[List[int], List[int]]] = []
        overlap_notes: List[str] = []
        test_pid_counts: Dict[str, int] = {}

        for f_id in range(1, num_folds + 1):
            spec = folds_spec[f_id]
            missing_tr = [p for p in spec["train_pids"] if p not in pid_to_idx]
            missing_te = [p for p in spec["test_pids"] if p not in pid_to_idx]
            if missing_tr or missing_te:
                raise KeyError(
                    f"Official split table Fold {f_id} subjects missing from loaded cache: "
                    f"missing_train={missing_tr}, missing_test={missing_te}"
                )

            tr_idx = sorted(pid_to_idx[p] for p in spec["train_pids"])
            te_idx = sorted(pid_to_idx[p] for p in spec["test_pids"])
            assert len(tr_idx) == len(set(tr_idx)) and len(tr_idx) > 0, f"Fold {f_id} invalid Train entry"
            assert len(te_idx) == len(set(te_idx)) and len(te_idx) > 0, f"Fold {f_id} invalid Test entry"

            overlap_idx = sorted(set(tr_idx) & set(te_idx))
            if overlap_idx:
                overlap_pids = [str(subs[i]["pid"]) for i in overlap_idx]
                overlap_notes.append(f"Fold {f_id} Train/Test overlap: {len(overlap_pids)} subjects {overlap_pids}")

            for i in te_idx:
                p_str = str(subs[i]["pid"])
                test_pid_counts[p_str] = test_pid_counts.get(p_str, 0) + 1

            folds.append((tr_idx, te_idx))

        dup_test_pids = sorted((p for p, cnt in test_pid_counts.items() if cnt > 1), key=lambda x: normalize_cmdc_pid(x))
        missing_test_pids = sorted(
            (str(rec["pid"]) for rec in subs if str(rec["pid"]) not in test_pid_counts),
            key=lambda x: normalize_cmdc_pid(x),
        )
        print(f"Using official 5-fold split file: {official_xlsx}")
        if overlap_notes or dup_test_pids or missing_test_pids:
            details: List[str] = list(overlap_notes)
            if dup_test_pids:
                details.append(f"Duplicate test subjects across folds: {len(dup_test_pids)} subjects {dup_test_pids}")
            if missing_test_pids:
                details.append(f"Subjects uncovered by any test fold: {len(missing_test_pids)} subjects {missing_test_pids}")
            print("Official split file note: " + " | ".join(details))
        return folds

    if split_mode == "stratified":
        joint_strata = [
            int(round(float(rec.get("mdd_binary", 1.0 if rec["y"] >= CUTOFF else 0.0)))) * 2
            + int(bool(rec.get("has_visual", False)))
            for rec in subs
        ]
        counts: Dict[int, int] = {}
        for s in joint_strata:
            counts[s] = counts.get(s, 0) + 1
        if min(counts.values()) >= num_folds:
            strata = joint_strata
            strat_desc = "(mdd_binary, has_visual)"
        else:
            strata = [
                int(round(float(rec.get("mdd_binary", 1.0 if rec["y"] >= CUTOFF else 0.0))))
                for rec in subs
            ]
            strat_desc = "mdd_binary"

        try:
            from sklearn.model_selection import StratifiedKFold

            skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=int(split_seed))
            folds = [
                (tr_arr.tolist(), te_arr.tolist())
                for tr_arr, te_arr in skf.split(np.zeros(n_total), np.asarray(strata))
            ]
        except Exception:
            folds = _stratified_kfold_fallback(strata, n_splits=num_folds, seed=int(split_seed))

        seen_test: List[int] = []
        for f_idx, (tr_idx, te_idx) in enumerate(folds, start=1):
            tr_set = set(tr_idx)
            te_set = set(te_idx)
            assert tr_set.isdisjoint(te_set), f"Fold {f_idx} has train/test subject overlap."
            assert len(tr_set) + len(te_set) == n_total, f"Fold {f_idx} total split size does not equal {n_total}！"
            seen_test.extend(te_idx)

        assert len(seen_test) == n_total and set(seen_test) == set(range(n_total)), (
            f"5-fold test sets do not cover all {n_total} subjects without duplicates."
        )
        print(f"Stratified {num_folds}-Fold CV stratification key: {strat_desc} | seed={split_seed} | N={n_total}")
        return folds

    raise ValueError(f"Unsupported split_mode={split_mode!r}, expected 'official' or 'stratified'.")


@torch.no_grad()
def evaluate_loader(
    model: CPDMLNet,
    loader: DataLoader,
    active_mods: Tuple[str, ...],
    cfg: CPDMLConfig,
    device: str,
) -> Tuple[dict, dict]:
    model.eval()
    preds_all: List[torch.Tensor] = []
    probs_all: List[torch.Tensor] = []
    logits_all: List[torch.Tensor] = []
    std_all: List[torch.Tensor] = []
    sigma_total_all: List[torch.Tensor] = []
    var_alea_all: List[torch.Tensor] = []
    var_disagree_all: List[torch.Tensor] = []
    delta_syn_abs_all: List[torch.Tensor] = []
    q05_all: List[torch.Tensor] = []
    q95_all: List[torch.Tensor] = []
    w_sub_all: List[torch.Tensor] = []
    w_sub_lat_all: List[torch.Tensor] = []
    syn_ratio_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []

    for batch_cpu in loader:
        batch = _move_batch(batch_cpu, device)
        pred_b, aux_b = model(batch, active_mods=active_mods)
        preds_all.append(pred_b.detach().cpu().float().view(-1))
        probs_all.append(aux_b["probs"].detach().cpu().float())
        logits_all.append(aux_b["logits"].detach().cpu().float())
        std_all.append(aux_b["y_std_pred"].detach().cpu().float().view(-1))
        sigma_total_all.append(aux_b["sigma_total"].detach().cpu().float().view(-1))
        var_alea_all.append(aux_b["var_alea"].detach().cpu().float().view(-1))
        var_disagree_all.append(aux_b.get("var_disagree", aux_b["var_epi"]).detach().cpu().float().view(-1))
        delta_syn_abs_all.append(aux_b["delta_syn_abs"].detach().cpu().float().view(-1))
        q05_all.append(aux_b["q05"].detach().cpu().float().view(-1))
        q95_all.append(aux_b["q95"].detach().cpu().float().view(-1))
        w_sub_all.append(aux_b["w_sub"].detach().cpu().float())
        w_sub_lat_all.append(aux_b["w_sub_lat"].detach().cpu().float())
        syn_ratio_all.append(aux_b["syn_ratio"].detach().cpu().float().view(-1))
        labels_all.append(batch["y"].detach().cpu().float().view(-1))

    preds = torch.cat(preds_all, dim=0) if preds_all else torch.zeros(0, dtype=torch.float32)
    probs = (
        torch.cat(probs_all, dim=0)
        if probs_all
        else torch.zeros((0, model.ordinal_head.num_thresholds), dtype=torch.float32)
    )
    logits = (
        torch.cat(logits_all, dim=0)
        if logits_all
        else torch.zeros((0, model.ordinal_head.num_thresholds), dtype=torch.float32)
    )
    y_std_pred = torch.cat(std_all, dim=0) if std_all else torch.zeros(0, dtype=torch.float32)
    sigma_total = torch.cat(sigma_total_all, dim=0) if sigma_total_all else torch.zeros(0, dtype=torch.float32)
    var_alea = torch.cat(var_alea_all, dim=0) if var_alea_all else torch.zeros(0, dtype=torch.float32)
    var_disagree = torch.cat(var_disagree_all, dim=0) if var_disagree_all else torch.zeros(0, dtype=torch.float32)
    delta_syn_abs = torch.cat(delta_syn_abs_all, dim=0) if delta_syn_abs_all else torch.zeros(0, dtype=torch.float32)
    q05 = torch.cat(q05_all, dim=0) if q05_all else torch.zeros(0, dtype=torch.float32)
    q95 = torch.cat(q95_all, dim=0) if q95_all else torch.zeros(0, dtype=torch.float32)
    w_sub = (
        torch.cat(w_sub_all, dim=0)
        if w_sub_all
        else torch.zeros((0, len(active_mods)), dtype=torch.float32)
    )
    w_sub_lat = (
        torch.cat(w_sub_lat_all, dim=0)
        if w_sub_lat_all
        else torch.zeros((0, len(active_mods)), dtype=torch.float32)
    )
    syn_ratio = torch.cat(syn_ratio_all, dim=0) if syn_ratio_all else torch.zeros(0, dtype=torch.float32)
    labels = torch.cat(labels_all, dim=0) if labels_all else torch.zeros(0, dtype=torch.float32)
    pids = [str(rec["pid"]) for rec in loader.dataset.records] if hasattr(loader.dataset, "records") else []
    assert len(pids) == int(preds.numel()), f"pids count ({len(pids)}) != preds count ({preds.numel()})"
    y_std_target = float(model.ordinal_head.y_std.detach().cpu().item())

    metrics = compute_metrics(
        preds=preds,
        labels=labels,
        cutoff=cfg.cutoff,
        task_type=cfg.task_type,
        probs=probs,
        y_std_pred=y_std_pred,
        q05=q05,
        q95=q95,
        taus=model.ordinal_head.taus,
        delta_tau=model.ordinal_head.delta_tau,
        logits=logits,
        delta_tau_tilde=float(model.ordinal_head.get_delta_tau_tilde().detach().cpu().item()),
    )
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
        "delta_syn_abs": delta_syn_abs,
        "q05": q05,
        "q95": q95,
        "w_sub": w_sub,
        "w_sub_lat": w_sub_lat,
        "syn_ratio": syn_ratio,
        "labels": labels,
    }
    return metrics, bundle


def _run_fold_training(
    subs: List[dict],
    tr_idx: List[int],
    te_idx: List[int],
    stats: Dict[str, dict],
    cfg: CPDMLConfig,
    fold_id: int,
    quiet: bool = False,
    split_tag_override: Optional[str] = None,
) -> dict:

    set_seed(cfg.seed)
    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    active_mods = tuple(cfg.mods)
    is_multimodal = len(active_mods) > 1
    dims = {m: int(stats[m]["out_dim"]) for m in active_mods}

    tr_loader = build_dataloader(
        subs,
        tr_idx,
        stats=stats,
        clip_z=cfg.clip_z,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        mods=active_mods,
    )
    te_loader = build_dataloader(
        subs,
        te_idx,
        stats=stats,
        clip_z=cfg.clip_z,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        mods=active_mods,
    )

    model = CPDMLNet(
        dims=dims,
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

    criterion = CPDMLLoss(
        uni_weight=cfg.uni_weight,
        prox_weight=cfg.prox_weight,
        task_type=cfg.task_type,
        ccc_weight=cfg.ccc_weight,
        is_scale=cfg.is_scale,
        dl_scale=cfg.dl_scale,
    )

    y_tr_all = torch.tensor([float(subs[i]["y"]) for i in tr_idx], device=device, dtype=torch.float32)
    tgt_stats = stats.get("target", {"mean": 0.0, "std": 1.0})
    model.set_target_stats(float(tgt_stats["mean"]), float(tgt_stats["std"]))
    model.load_init_bases(stats, allow_rbf=cfg.allow_rbf, allow_tp=cfg.allow_tp)
    if "tau0_prior" in stats or "err_corr" in stats:
        model.set_fusion_priors(stats.get("tau0_prior"), stats.get("err_corr"))
    elif "oos_prior" in stats:
        model.set_oos_prior(stats["oos_prior"])
    criterion.set_cohort_reference(y_tr_all, taus=model.ordinal_head.taus)

    if cfg.freeze_tau_net:
        with torch.no_grad():
            for m in active_mods:
                enc = model.encoders[m]
                enc.tau_net.weight.zero_()
                enc.tau_net.bias.zero_()
                enc.tau_net.weight.requires_grad_(False)
                enc.tau_net.bias.requires_grad_(False)
    if cfg.freeze_delta_L:
        with torch.no_grad():
            model.cpsf.delta_L.zero_()
            model.cpsf.delta_L.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.get_optimizer_param_groups(cfg.lr, cfg.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, cfg.epochs),
        eta_min=cfg.eta_min,
    )

    best_score = -float("inf")
    best_epoch = 1
    best_metrics: Optional[dict] = None

    last_metrics: Optional[dict] = None
    last_eval: Optional[dict] = None
    te_labels = torch.zeros(0, dtype=torch.float32)
    split_tag = split_tag_override if split_tag_override is not None else f"Fold {fold_id}/{cfg.num_folds}"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        warmup_fusion = is_multimodal and (epoch <= cfg.warmup_epochs)
        if cfg.uni_schedule == "cosine" and cfg.uni_weight > 0.0:
            criterion.uni_weight = float(cfg.uni_weight) * 0.5 * (
                1.0 + math.cos(math.pi * (epoch - 1) / max(1, cfg.epochs))
            )
        else:
            criterion.uni_weight = float(cfg.uni_weight)
        loss_sum = 0.0
        n_samples = 0
        tr_preds_list: List[torch.Tensor] = []
        tr_targets_list: List[torch.Tensor] = []

        for batch_cpu in tr_loader:
            batch = _move_batch(batch_cpu, device)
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

            bs_cur = int(batch["y"].numel())
            loss_sum += float(loss.detach().item()) * bs_cur
            n_samples += bs_cur
            pred_log = pred_tr.detach().clamp(float(model.y_min), float(model.y_max))
            tr_preds_list.append(pred_log.cpu().float().view(-1))
            tr_targets_list.append(batch["y"].detach().cpu().float().view(-1))

        scheduler.step()

        avg_loss = loss_sum / max(1, n_samples)
        tr_metrics = compute_metrics(
            torch.cat(tr_preds_list, dim=0),
            torch.cat(tr_targets_list, dim=0),
            cutoff=cfg.cutoff,
            task_type=cfg.task_type,
        )
        te_metrics, te_bundle = evaluate_loader(model, te_loader, active_mods, cfg, device)
        te_labels = te_bundle["labels"]

        eligible = (not is_multimodal) or (epoch > cfg.warmup_epochs) or (cfg.epochs <= cfg.warmup_epochs)
        score = _primary_score(te_metrics, cfg.task_type, select_metric=cfg.select_metric)
        refreshed = False
        if eligible and not math.isnan(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = copy.deepcopy(te_metrics)
            refreshed = True

        last_metrics = te_metrics
        last_eval = _clone_bundle(te_bundle)
        if not quiet:
            print(
                _fmt_epoch_line(
                    split_tag=split_tag,
                    epoch=epoch,
                    total_epochs=cfg.epochs,
                    tr_loss=avg_loss,
                    tr_metrics=tr_metrics,
                    ev_name="Test",
                    ev_metrics=te_metrics,
                    task_type=cfg.task_type,
                    is_best=refreshed,
                )
            )

    last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_metrics is None:
        best_epoch = cfg.epochs
        best_metrics = copy.deepcopy(last_metrics)

    return {
        "fold_id": fold_id,
        "taus": model.ordinal_head.taus.detach().cpu().clone(),
        "delta_tau": float(model.ordinal_head.delta_tau),
        "last_metrics": last_metrics,
        "last_eval": last_eval,
        "last_preds": last_eval["preds"],
        "last_probs": last_eval["probs"],
        "last_logits": last_eval["logits"],
        "last_std_pred": last_eval["std_pred"],
        "last_sigma_total": last_eval["sigma_total"],
        "last_y_std_target": last_eval["y_std_target"],
        "last_var_alea": last_eval["var_alea"],
        "last_var_disagree": last_eval["var_disagree"],
        "last_delta_syn_abs": last_eval["delta_syn_abs"],
        "last_q05": last_eval["q05"],
        "last_q95": last_eval["q95"],
        "last_w_sub": last_eval["w_sub"],
        "last_w_sub_lat": last_eval["w_sub_lat"],
        "last_syn_ratio": last_eval["syn_ratio"],
        "last_state_dict": last_state_dict,
        "labels": te_labels,
        "peak_epoch_diagnostic": best_epoch,
        "peak_metrics_diagnostic": best_metrics,
    }


def _parse_mods(mods_arg: Optional[str]) -> Tuple[str, ...]:
    if mods_arg is None or not mods_arg.strip():
        return MODS
    parsed: List[str] = []
    for raw in mods_arg.split(","):
        m = raw.strip().lower()
        if not m:
            continue
        if m not in MODS:
            raise ValueError(f"Unsupported modality {m!r} for {DATASET_NAME}; expected subset of {MODS}.")
        if m not in parsed:
            parsed.append(m)
    if not parsed:
        raise ValueError(f"Empty --mods specification; expected subset of {MODS}.")
    return tuple(parsed)


def _aggregate_fold_metrics(fold_metrics: List[dict]) -> Dict[str, Dict[str, float]]:
    keys = ["ccc", "mae", "rmse", "auc", "crps", "picp90", "mpiw90", "winkler90", "unccorr", "val_logscore"]
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(m[k]) for m in fold_metrics if k in m and not math.isnan(float(m[k]))]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            summary[k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}
        else:
            summary[k] = {"mean": float("nan"), "std": float("nan")}
    return summary


def _fmt_mean_std_metrics(summary: Dict[str, Dict[str, float]]) -> str:
    order = [
        ("ccc", "CCC"),
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("auc", "AUC"),
        ("crps", "CRPS"),
        ("picp90", "PICP90"),
        ("mpiw90", "MPIW90"),
        ("unccorr", "UncCorr"),
    ]
    return " ".join(f"{label}={summary[k]['mean']:.4f}±{summary[k]['std']:.4f}" for k, label in order)


def _compute_subgroup_summary(
    mask: np.ndarray,
    preds_all: torch.Tensor,
    y_test_all: torch.Tensor,
    probs_all: torch.Tensor,
    std_pred_all: torch.Tensor,
    q05_all: torch.Tensor,
    q95_all: torch.Tensor,
    w_sub_all: torch.Tensor,
    mdd_bin: np.ndarray,
    active_mods: Tuple[str, ...],
    cutoff: float,
    taus: torch.Tensor,
    delta_tau: float,
) -> Optional[dict]:
    idx_np = np.where(mask)[0]
    if len(idx_np) == 0:
        return None
    idx_t = torch.from_numpy(idx_np).long()
    m_dict = compute_metrics(
        preds=preds_all[idx_t],
        labels=y_test_all[idx_t],
        cutoff=cutoff,
        task_type="regression",
        probs=probs_all[idx_t],
        y_std_pred=std_pred_all[idx_t],
        q05=q05_all[idx_t],
        q95=q95_all[idx_t],
        taus=taus,
        delta_tau=delta_tau,
    )
    mean_std = float(std_pred_all[idx_t].mean().item())
    mean_w_vec = w_sub_all[idx_t].mean(dim=0)
    mean_w_map = {m: float(mean_w_vec[i].item()) for i, m in enumerate(active_mods)}
    mdd_auc = _roc_auc(mdd_bin[idx_np].astype(np.int64), preds_all[idx_t].numpy().astype(np.float64))
    return {
        "count": int(len(idx_np)),
        "metrics": m_dict,
        "mdd_auc": float(mdd_auc),
        "mean_std_pred": mean_std,
        "mean_w_sub": mean_w_map,
    }


def _build_inner_4fold_splits(
    subs: List[dict],
    tr_idx: List[int],
    te_idx: List[int],
    num_inner: int = 4,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:

    te_set = set(te_idx)
    pool = [i for i in tr_idx if i not in te_set]
    if len(pool) < num_inner:
        raise RuntimeError(f"Inner pool size ({len(pool)}) < num_inner ({num_inner}).")

    joint_strata = [
        int(round(float(subs[i].get("mdd_binary", 1.0 if subs[i]["y"] >= CUTOFF else 0.0)))) * 2
        + int(bool(subs[i].get("has_visual", False)))
        for i in pool
    ]
    counts: Dict[int, int] = {}
    for s in joint_strata:
        counts[s] = counts.get(s, 0) + 1
    if min(counts.values()) >= num_inner:
        strata = joint_strata
    else:
        strata = [
            int(round(float(subs[i].get("mdd_binary", 1.0 if subs[i]["y"] >= CUTOFF else 0.0))))
            for i in pool
        ]

    try:
        from sklearn.model_selection import StratifiedKFold

        skf = StratifiedKFold(n_splits=num_inner, shuffle=True, random_state=int(seed))
        local_folds = [
            (ltr.tolist(), lcal.tolist())
            for ltr, lcal in skf.split(np.zeros(len(pool)), np.asarray(strata))
        ]
    except Exception:
        local_folds = _stratified_kfold_fallback(strata, n_splits=num_inner, seed=int(seed))

    out_folds: List[Tuple[List[int], List[int]]] = []
    for ltr, lcal in local_folds:
        in_tr = [pool[u] for u in ltr]
        in_cal = [pool[u] for u in lcal]
        assert set(in_tr).isdisjoint(set(in_cal))
        assert set(in_tr).isdisjoint(te_set) and set(in_cal).isdisjoint(te_set)
        out_folds.append((in_tr, in_cal))
    return out_folds


def _run_nested_conformal(
    subs: List[dict],
    folds: List[Tuple[List[int], List[int]]],
    cfg: CPDMLConfig,
    out_dir: Path,
) -> None:

    active_mods = tuple(cfg.mods)
    is_multimodal = len(active_mods) > 1
    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"

    cal_outer_fold_all: List[np.ndarray] = []
    cal_inner_fold_all: List[np.ndarray] = []
    cal_pids_all: List[str] = []
    cal_y_true_all: List[np.ndarray] = []
    cal_y_pred_all: List[np.ndarray] = []
    cal_probs_all: List[np.ndarray] = []
    cal_logits_all: List[np.ndarray] = []
    cal_y_std_pred_all: List[np.ndarray] = []
    cal_sigma_total_all: List[np.ndarray] = []
    cal_y_std_target_all: List[np.ndarray] = []
    cal_var_alea_all: List[np.ndarray] = []
    cal_var_disagree_all: List[np.ndarray] = []
    cal_q05_all: List[np.ndarray] = []
    cal_q95_all: List[np.ndarray] = []
    cal_w_sub_all: List[np.ndarray] = []
    cal_w_sub_lat_all: List[np.ndarray] = []
    cal_syn_ratio_all: List[np.ndarray] = []
    cal_delta_syn_abs_all: List[np.ndarray] = []

    test_outer_fold_all: List[np.ndarray] = []
    test_pids_all: List[str] = []
    test_y_true_all: List[np.ndarray] = []
    test_inner_y_pred_all: List[np.ndarray] = []
    test_inner_probs_all: List[np.ndarray] = []
    test_inner_logits_all: List[np.ndarray] = []
    test_inner_y_std_pred_all: List[np.ndarray] = []
    test_inner_sigma_total_all: List[np.ndarray] = []
    test_inner_y_std_target_all: List[np.ndarray] = []
    test_inner_var_alea_all: List[np.ndarray] = []
    test_inner_var_disagree_all: List[np.ndarray] = []
    test_inner_q05_all: List[np.ndarray] = []
    test_inner_q95_all: List[np.ndarray] = []
    test_inner_w_sub_all: List[np.ndarray] = []
    test_inner_w_sub_lat_all: List[np.ndarray] = []
    test_inner_syn_ratio_all: List[np.ndarray] = []
    test_inner_delta_syn_abs_all: List[np.ndarray] = []

    print("\n" + "=" * 80)
    print(f">>> [Nested Conformal] Running 4-fold inner calibration per outer fold (seed={cfg.seed})...")
    for fold_id, (tr_idx, te_idx) in enumerate(folds, start=1):
        inner_folds = _build_inner_4fold_splits(
            subs=subs,
            tr_idx=tr_idx,
            te_idx=te_idx,
            num_inner=4,
            seed=int(cfg.split_seed) + fold_id,
        )

        te_inner_preds: List[np.ndarray] = []
        te_inner_probs: List[np.ndarray] = []
        te_inner_logits: List[np.ndarray] = []
        te_inner_std: List[np.ndarray] = []
        te_inner_sig: List[np.ndarray] = []
        te_inner_ytgt: List[np.ndarray] = []
        te_inner_va: List[np.ndarray] = []
        te_inner_vd: List[np.ndarray] = []
        te_inner_q05: List[np.ndarray] = []
        te_inner_q95: List[np.ndarray] = []
        te_inner_ws: List[np.ndarray] = []
        te_inner_wsl: List[np.ndarray] = []
        te_inner_sr: List[np.ndarray] = []
        te_inner_dsa: List[np.ndarray] = []

        for inner_id, (in_tr_idx, in_cal_idx) in enumerate(inner_folds, start=1):
            in_stats = compute_fold_stats(
                subs,
                in_tr_idx,
                clip_z=cfg.clip_z,
                mods=active_mods,
                d_lat=cfg.d_lat,
                allow_rbf=cfg.allow_rbf,
                allow_tp=cfg.allow_tp,
            )
            in_cfg = copy.copy(cfg)
            in_cfg.dims = {m: int(in_stats[m]["out_dim"]) for m in active_mods}

            in_res = _run_fold_training(
                subs=subs,
                tr_idx=in_tr_idx,
                te_idx=in_cal_idx,
                stats=in_stats,
                cfg=in_cfg,
                fold_id=fold_id,
                quiet=True,
                split_tag_override=f"Nest F{fold_id}.{inner_id}",
            )
            cal_b = in_res["last_eval"]
            n_cal_i = int(cal_b["labels"].numel())
            cal_outer_fold_all.append(np.full(n_cal_i, fold_id, dtype=np.int64))
            cal_inner_fold_all.append(np.full(n_cal_i, inner_id, dtype=np.int64))
            cal_pids_all.extend(cal_b["pids"])
            cal_y_true_all.append(cal_b["labels"].numpy())
            cal_y_pred_all.append(cal_b["preds"].numpy())
            cal_probs_all.append(cal_b["probs"].numpy())
            cal_logits_all.append(cal_b["logits"].numpy())
            cal_y_std_pred_all.append(cal_b["std_pred"].numpy())
            cal_sigma_total_all.append(cal_b["sigma_total"].numpy())
            cal_y_std_target_all.append(np.full(n_cal_i, float(cal_b["y_std_target"]), dtype=np.float32))
            cal_var_alea_all.append(cal_b["var_alea"].numpy())
            cal_var_disagree_all.append(cal_b["var_disagree"].numpy())
            cal_q05_all.append(cal_b["q05"].numpy())
            cal_q95_all.append(cal_b["q95"].numpy())
            cal_w_sub_all.append(cal_b["w_sub"].numpy())
            cal_w_sub_lat_all.append(cal_b["w_sub_lat"].numpy())
            cal_syn_ratio_all.append(cal_b["syn_ratio"].numpy())
            cal_delta_syn_abs_all.append(cal_b["delta_syn_abs"].numpy())

            in_model = CPDMLNet(
                dims=in_cfg.dims,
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
            in_model.load_init_bases(in_stats, allow_rbf=cfg.allow_rbf, allow_tp=cfg.allow_tp)
            in_model.load_state_dict(in_res["last_state_dict"])
            te_loader = build_dataloader(
                subs,
                te_idx,
                stats=in_stats,
                clip_z=cfg.clip_z,
                batch_size=cfg.batch_size,
                shuffle=False,
                drop_last=False,
                mods=active_mods,
            )
            _, te_b = evaluate_loader(in_model, te_loader, active_mods, in_cfg, device)
            n_te_k = int(te_b["labels"].numel())
            te_inner_preds.append(te_b["preds"].numpy())
            te_inner_probs.append(te_b["probs"].numpy())
            te_inner_logits.append(te_b["logits"].numpy())
            te_inner_std.append(te_b["std_pred"].numpy())
            te_inner_sig.append(te_b["sigma_total"].numpy())
            te_inner_ytgt.append(np.full(n_te_k, float(te_b["y_std_target"]), dtype=np.float32))
            te_inner_va.append(te_b["var_alea"].numpy())
            te_inner_vd.append(te_b["var_disagree"].numpy())
            te_inner_q05.append(te_b["q05"].numpy())
            te_inner_q95.append(te_b["q95"].numpy())
            te_inner_ws.append(te_b["w_sub"].numpy())
            te_inner_wsl.append(te_b["w_sub_lat"].numpy())
            te_inner_sr.append(te_b["syn_ratio"].numpy())
            te_inner_dsa.append(te_b["delta_syn_abs"].numpy())
            print(
                f"  [Nested F{fold_id}.{inner_id}] n_tr={len(in_tr_idx)} n_cal={len(in_cal_idx)} "
                f"Cal CRPS={in_res['last_metrics']['crps']:.4f} MAE={in_res['last_metrics']['mae']:.4f}"
            )

        n_te_k = len(te_idx)
        test_outer_fold_all.append(np.full(n_te_k, fold_id, dtype=np.int64))
        test_pids_all.extend([str(subs[i]["pid"]) for i in te_idx])
        test_y_true_all.append(np.asarray([float(subs[i]["y"]) for i in te_idx], dtype=np.float32))
        test_inner_y_pred_all.append(np.stack(te_inner_preds, axis=1))
        test_inner_probs_all.append(np.stack(te_inner_probs, axis=1))
        test_inner_logits_all.append(np.stack(te_inner_logits, axis=1))
        test_inner_y_std_pred_all.append(np.stack(te_inner_std, axis=1))
        test_inner_sigma_total_all.append(np.stack(te_inner_sig, axis=1))
        test_inner_y_std_target_all.append(np.stack(te_inner_ytgt, axis=1))
        test_inner_var_alea_all.append(np.stack(te_inner_va, axis=1))
        test_inner_var_disagree_all.append(np.stack(te_inner_vd, axis=1))
        test_inner_q05_all.append(np.stack(te_inner_q05, axis=1))
        test_inner_q95_all.append(np.stack(te_inner_q95, axis=1))
        test_inner_w_sub_all.append(np.stack(te_inner_ws, axis=1))
        test_inner_w_sub_lat_all.append(np.stack(te_inner_wsl, axis=1))
        test_inner_syn_ratio_all.append(np.stack(te_inner_sr, axis=1))
        test_inner_delta_syn_abs_all.append(np.stack(te_inner_dsa, axis=1))

    test_inner_y_pred = np.concatenate(test_inner_y_pred_all, axis=0)
    test_inner_probs = np.concatenate(test_inner_probs_all, axis=0)
    test_inner_logits = np.concatenate(test_inner_logits_all, axis=0)
    test_inner_y_std_pred = np.concatenate(test_inner_y_std_pred_all, axis=0)
    test_inner_sigma_total = np.concatenate(test_inner_sigma_total_all, axis=0)
    test_inner_y_std_target = np.concatenate(test_inner_y_std_target_all, axis=0)
    test_inner_var_alea = np.concatenate(test_inner_var_alea_all, axis=0)
    test_inner_var_disagree = np.concatenate(test_inner_var_disagree_all, axis=0)
    test_inner_q05 = np.concatenate(test_inner_q05_all, axis=0)
    test_inner_q95 = np.concatenate(test_inner_q95_all, axis=0)
    test_inner_w_sub = np.concatenate(test_inner_w_sub_all, axis=0)
    test_inner_w_sub_lat = np.concatenate(test_inner_w_sub_lat_all, axis=0)
    test_inner_syn_ratio = np.concatenate(test_inner_syn_ratio_all, axis=0)
    test_inner_delta_syn_abs = np.concatenate(test_inner_delta_syn_abs_all, axis=0)

    nested_payload = {
        "cal_outer_fold": np.concatenate(cal_outer_fold_all, axis=0),
        "cal_inner_fold": np.concatenate(cal_inner_fold_all, axis=0),
        "cal_pids": np.asarray(cal_pids_all, dtype=str),
        "cal_y_true": np.concatenate(cal_y_true_all, axis=0),
        "cal_y_pred": np.concatenate(cal_y_pred_all, axis=0),
        "cal_probs": np.concatenate(cal_probs_all, axis=0),
        "cal_logits": np.concatenate(cal_logits_all, axis=0),
        "cal_y_std_pred": np.concatenate(cal_y_std_pred_all, axis=0),
        "cal_sigma_total": np.concatenate(cal_sigma_total_all, axis=0),
        "cal_y_std_target": np.concatenate(cal_y_std_target_all, axis=0),
        "cal_var_alea": np.concatenate(cal_var_alea_all, axis=0),
        "cal_var_disagree": np.concatenate(cal_var_disagree_all, axis=0),
        "cal_q05": np.concatenate(cal_q05_all, axis=0),
        "cal_q95": np.concatenate(cal_q95_all, axis=0),
        "cal_w_sub": np.concatenate(cal_w_sub_all, axis=0),
        "cal_w_sub_lat": np.concatenate(cal_w_sub_lat_all, axis=0),
        "cal_syn_ratio": np.concatenate(cal_syn_ratio_all, axis=0),
        "cal_delta_syn_abs": np.concatenate(cal_delta_syn_abs_all, axis=0),
        "test_outer_fold": np.concatenate(test_outer_fold_all, axis=0),
        "test_pids": np.asarray(test_pids_all, dtype=str),
        "test_y_true": np.concatenate(test_y_true_all, axis=0),
        "test_inner_y_pred": test_inner_y_pred,
        "test_inner_probs": test_inner_probs,
        "test_inner_logits": test_inner_logits,
        "test_inner_y_std_pred": test_inner_y_std_pred,
        "test_inner_sigma_total": test_inner_sigma_total,
        "test_inner_y_std_target": test_inner_y_std_target,
        "test_inner_var_alea": test_inner_var_alea,
        "test_inner_var_disagree": test_inner_var_disagree,
        "test_inner_q05": test_inner_q05,
        "test_inner_q95": test_inner_q95,
        "test_inner_w_sub": test_inner_w_sub,
        "test_inner_w_sub_lat": test_inner_w_sub_lat,
        "test_inner_syn_ratio": test_inner_syn_ratio,
        "test_inner_delta_syn_abs": test_inner_delta_syn_abs,

        "pids": np.asarray(test_pids_all, dtype=str),
        "y_true": np.concatenate(test_y_true_all, axis=0),
        "y_pred": test_inner_y_pred.mean(axis=1),
        "probs": test_inner_probs.mean(axis=1),
        "logits": test_inner_logits.mean(axis=1),
        "y_std_pred": test_inner_y_std_pred.mean(axis=1),
        "sigma_total": test_inner_sigma_total.mean(axis=1),
        "y_std_target": np.asarray(float(test_inner_y_std_target.mean()), dtype=np.float32),
        "var_alea": test_inner_var_alea.mean(axis=1),
        "var_disagree": test_inner_var_disagree.mean(axis=1),
        "q05": test_inner_q05.mean(axis=1),
        "q95": test_inner_q95.mean(axis=1),
        "w_sub": test_inner_w_sub.mean(axis=1),
        "w_sub_lat": test_inner_w_sub_lat.mean(axis=1),
        "syn_ratio": test_inner_syn_ratio.mean(axis=1),
        "delta_syn_abs": test_inner_delta_syn_abs.mean(axis=1),
    }
    np.savez(out_dir / "nested_conformal.npz", **nested_payload)
    print(f">>> [Nested Conformal] Saved {out_dir / 'nested_conformal.npz'} "
          f"(N_cal={len(cal_pids_all)}, N_test={len(test_pids_all)})")
    print("=" * 80)


def run_pipeline(cfg: CPDMLConfig) -> dict:
    subs = load_cmdc_data(
        str(cfg.cache_dir),
        str(cfg.split_csv_dir) if cfg.split_csv_dir is not None else None,
        turns_subdir=cfg.turns_subdir,
    )
    if not subs:
        raise RuntimeError(f"Not found in {cfg.cache_dir} contains no CMDC subject records.")

    active_mods = tuple(cfg.mods)
    raw_dims = {m: int(subs[0][m].shape[1]) for m in active_mods}
    n_total = len(subs)
    n_vis = sum(1 for r in subs if r["has_visual"])
    n_novis = n_total - n_vis
    n_mdd = sum(1 for r in subs if r["mdd_binary"] >= 0.5)
    n_hc = n_total - n_mdd

    print(
        f"[{cfg.dataset_name}] N={n_total} (HC={n_hc}, MDD={n_mdd} | "
        f"has_visual=True:{n_vis}, has_visual=False:{n_novis}) | "
        f"Mods=" + ", ".join(f"{m}:{raw_dims[m]}" for m in active_mods)
    )
    print(
        f"[Config] seed={cfg.seed} folds={cfg.num_folds} split_mode={cfg.split_mode} "
        f"epochs={cfg.epochs} bs={cfg.batch_size} lr={cfg.lr:g} wd={cfg.weight_decay:g} "
        f"fdrop={cfg.feat_dropout:g} mdrop={cfg.modality_dropout:g} ablation={cfg.ablation} "
        f"d_lat={cfg.d_lat} cvar_alpha={cfg.cvar_alpha:g} warmup={cfg.warmup_epochs} "
        f"uni_w={cfg.uni_weight:g}({cfg.uni_schedule}) prox_w={cfg.prox_weight:g} ccc_w={cfg.ccc_weight:g} "
        f"is_s={cfg.is_scale:g} dl_s={cfg.dl_scale:g} rbf={cfg.allow_rbf} tp={cfg.allow_tp} "
        f"use_synergy={cfg.use_synergy} freeze_tau_net={cfg.freeze_tau_net} freeze_delta_L={cfg.freeze_delta_L}"
    )

    folds = build_cmdc_cv_folds(
        subs,
        num_folds=cfg.num_folds,
        split_mode=cfg.split_mode,
        split_seed=cfg.split_seed,
        split_csv_dir=cfg.split_csv_dir,
    )

    fold_split_summary: List[dict] = []
    print("[Split Summary] Per-fold official Train / Test subject counts:")
    for f_idx, (tr_idx, te_idx) in enumerate(folds, start=1):
        tr_vis = sum(1 for i in tr_idx if subs[i]["has_visual"])
        te_vis = sum(1 for i in te_idx if subs[i]["has_visual"])
        tr_mdd = sum(1 for i in tr_idx if subs[i]["mdd_binary"] >= 0.5)
        tr_hc = len(tr_idx) - tr_mdd
        te_mdd = sum(1 for i in te_idx if subs[i]["mdd_binary"] >= 0.5)
        te_hc = len(te_idx) - te_mdd
        print(
            f"  [Fold {f_idx}/{cfg.num_folds}] "
            f"Train={len(tr_idx)} (MDD={tr_mdd}, HC={tr_hc}, has_visual={tr_vis}) | "
            f"Test={len(te_idx)} (MDD={te_mdd}, HC={te_hc}, has_visual={te_vis})"
        )
        fold_split_summary.append({
            "fold": f_idx,
            "n_train": len(tr_idx),
            "n_train_mdd": tr_mdd,
            "n_train_hc": tr_hc,
            "n_train_has_visual": tr_vis,
            "n_test": len(te_idx),
            "n_test_mdd": te_mdd,
            "n_test_hc": te_hc,
            "n_test_has_visual": te_vis,
            "train_pids": [str(subs[i]["pid"]) for i in tr_idx],
            "test_pids": [str(subs[i]["pid"]) for i in te_idx],
        })

    out_dir = Path(cfg.ckpt_dir) / f"seed{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)


    pooled_preds_list: List[torch.Tensor] = []
    pooled_probs_list: List[torch.Tensor] = []
    pooled_logits_list: List[torch.Tensor] = []
    pooled_std_pred_list: List[torch.Tensor] = []
    pooled_sigma_total_list: List[torch.Tensor] = []
    pooled_y_std_target_list: List[np.ndarray] = []
    pooled_var_alea_list: List[torch.Tensor] = []
    pooled_var_disagree_list: List[torch.Tensor] = []
    pooled_delta_syn_abs_list: List[torch.Tensor] = []
    pooled_q05_list: List[torch.Tensor] = []
    pooled_q95_list: List[torch.Tensor] = []
    pooled_w_sub_list: List[torch.Tensor] = []
    pooled_w_sub_lat_list: List[torch.Tensor] = []
    pooled_syn_ratio_list: List[torch.Tensor] = []
    pooled_labels_list: List[torch.Tensor] = []
    pooled_fold_ids_list: List[int] = []
    pooled_pids_list: List[str] = []
    pooled_has_visual_list: List[bool] = []
    pooled_mdd_bin_list: List[float] = []

    fold_last_metrics: List[dict] = []
    fold_peak_diag: List[dict] = []
    ref_taus: Optional[torch.Tensor] = None
    ref_delta_tau: Optional[float] = None

    for fold_id, (tr_idx, te_idx) in enumerate(folds, start=1):
        tr_vis = sum(1 for i in tr_idx if subs[i]["has_visual"])
        te_vis = sum(1 for i in te_idx if subs[i]["has_visual"])
        print(
            f"\n==================== Fold {fold_id}/{cfg.num_folds} "
            f"(Train={len(tr_idx)} [vis={tr_vis}], Test={len(te_idx)} [vis={te_vis}]) ===================="
        )


        fold_stats = compute_fold_stats(
            subs,
            tr_idx,
            clip_z=cfg.clip_z,
            mods=active_mods,
            d_lat=cfg.d_lat,
            allow_rbf=cfg.allow_rbf,
            allow_tp=cfg.allow_tp,
        )
        cfg.dims = {m: int(fold_stats[m]["out_dim"]) for m in active_mods}
        print(
            f"[Prior Fold {fold_id}] Train tau0(w0): "
            + ", ".join(
                f"{m}={fold_stats['tau0_prior'][m]:.3f}({fold_stats['oos_prior'][m]:.3f})"
                for m in active_mods
            )
        )
        if len(active_mods) >= 2 and "err_corr" in fold_stats:
            rc = fold_stats["err_corr"]
            print(
                f"[Prior Fold {fold_id}] Train LW err_corr: "
                + ", ".join(
                    f"({active_mods[i]},{active_mods[j]})={float(rc[i, j].item()):.3f}"
                    for i in range(len(active_mods))
                    for j in range(i + 1, len(active_mods))
                )
            )

        fold_res = _run_fold_training(
            subs=subs,
            tr_idx=tr_idx,
            te_idx=te_idx,
            stats=fold_stats,
            cfg=cfg,
            fold_id=fold_id,
        )
        ref_taus = fold_res["taus"]
        ref_delta_tau = fold_res["delta_tau"]

        print(
            f">>> Fold {fold_id} @ Last Ep ({cfg.epochs:03d}): "
            f"{_fmt_eval_metrics(fold_res['last_metrics'], cfg.task_type)}"
        )
        print(
            f">>> Fold {fold_id} @ Ep ({fold_res['peak_epoch_diagnostic']:03d}) [Peak - Diagnostic Only]: "
            f"{_fmt_eval_metrics(fold_res['peak_metrics_diagnostic'], cfg.task_type)}"
        )

        f_preds = fold_res["last_preds"].detach().cpu().float().view(-1)
        f_probs = fold_res["last_probs"].detach().cpu().float()
        f_logits = fold_res["last_logits"].detach().cpu().float()
        f_std = fold_res["last_std_pred"].detach().cpu().float().view(-1)
        f_sigma_total = fold_res["last_sigma_total"].detach().cpu().float().view(-1)
        f_var_alea = fold_res["last_var_alea"].detach().cpu().float().view(-1)
        f_var_disagree = fold_res["last_var_disagree"].detach().cpu().float().view(-1)
        f_delta_syn_abs = fold_res["last_delta_syn_abs"].detach().cpu().float().view(-1)
        f_q05 = fold_res["last_q05"].detach().cpu().float().view(-1)
        f_q95 = fold_res["last_q95"].detach().cpu().float().view(-1)
        f_w = fold_res["last_w_sub"].detach().cpu().float()
        f_w_lat = fold_res["last_w_sub_lat"].detach().cpu().float()
        f_syn_ratio = fold_res["last_syn_ratio"].detach().cpu().float().view(-1)
        f_labels = fold_res["labels"].detach().cpu().float().view(-1)
        expected_labels = torch.tensor([float(subs[i]["y"]) for i in te_idx], dtype=torch.float32)

        assert f_preds.numel() == len(te_idx), (
            f"Fold {fold_id} test prediction count ({f_preds.numel()}) != test subject count ({len(te_idx)}) mismatch."
        )
        assert f_labels.numel() == len(te_idx) and torch.allclose(f_labels, expected_labels, atol=1e-5), (
            f"Fold {fold_id} test labels do not align with te_idx subject ordering."
        )

        pooled_preds_list.append(f_preds)
        pooled_probs_list.append(f_probs)
        pooled_logits_list.append(f_logits)
        pooled_std_pred_list.append(f_std)
        pooled_sigma_total_list.append(f_sigma_total)
        pooled_y_std_target_list.append(
            np.full(len(te_idx), float(fold_res["last_y_std_target"]), dtype=np.float32)
        )
        pooled_var_alea_list.append(f_var_alea)
        pooled_var_disagree_list.append(f_var_disagree)
        pooled_delta_syn_abs_list.append(f_delta_syn_abs)
        pooled_q05_list.append(f_q05)
        pooled_q95_list.append(f_q95)
        pooled_w_sub_list.append(f_w)
        pooled_w_sub_lat_list.append(f_w_lat)
        pooled_syn_ratio_list.append(f_syn_ratio)
        pooled_labels_list.append(f_labels)
        pooled_fold_ids_list.extend([int(fold_id)] * len(te_idx))
        pooled_pids_list.extend([str(subs[i]["pid"]) for i in te_idx])
        pooled_has_visual_list.extend([bool(subs[i]["has_visual"]) for i in te_idx])
        pooled_mdd_bin_list.extend([float(subs[i]["mdd_binary"]) for i in te_idx])

        fold_last_metrics.append({
            "fold": fold_id,
            "epoch": cfg.epochs,
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "n_train_has_visual": tr_vis,
            "n_test_has_visual": te_vis,
            **fold_res["last_metrics"],
        })
        fold_peak_diag.append({
            "fold": fold_id,
            "epoch": int(fold_res["peak_epoch_diagnostic"]),
            **fold_res["peak_metrics_diagnostic"],
        })

        torch.save(
            {
                "fold": fold_id,
                "train_pids": [subs[i]["pid"] for i in tr_idx],
                "test_pids": [subs[i]["pid"] for i in te_idx],
                "state_dict": fold_res["last_state_dict"],
                "epoch": cfg.epochs,
                "stats": _to_cpu_tree(fold_stats),
                "metrics": _to_json_safe(fold_res["last_metrics"]),
                "config": _to_json_safe(asdict(cfg)),
            },
            out_dir / f"fold{fold_id}_last.pt",
        )

    preds_all = torch.cat(pooled_preds_list, dim=0)
    probs_all = torch.cat(pooled_probs_list, dim=0)
    logits_all = torch.cat(pooled_logits_list, dim=0)
    std_pred_all = torch.cat(pooled_std_pred_list, dim=0)
    sigma_total_all = torch.cat(pooled_sigma_total_list, dim=0)
    y_std_target_per_sample = np.concatenate(pooled_y_std_target_list, axis=0)
    var_alea_all = torch.cat(pooled_var_alea_list, dim=0)
    var_disagree_all = torch.cat(pooled_var_disagree_list, dim=0)
    delta_syn_abs_all = torch.cat(pooled_delta_syn_abs_list, dim=0)
    q05_all = torch.cat(pooled_q05_list, dim=0)
    q95_all = torch.cat(pooled_q95_list, dim=0)
    w_sub_all = torch.cat(pooled_w_sub_list, dim=0)
    w_sub_lat_all = torch.cat(pooled_w_sub_lat_list, dim=0)
    syn_ratio_all = torch.cat(pooled_syn_ratio_list, dim=0)
    y_test_all = torch.cat(pooled_labels_list, dim=0)

    fold_ids = np.asarray(pooled_fold_ids_list, dtype=np.int64)
    pids_arr = np.asarray(pooled_pids_list)
    has_visual_arr = np.asarray(pooled_has_visual_list, dtype=bool)
    mdd_bin_arr = np.asarray(pooled_mdd_bin_list, dtype=np.float32)

    n_pooled = int(y_test_all.numel())
    n_unique_test = len(set(pooled_pids_list))


    fold_last_mean_std = _aggregate_fold_metrics(fold_last_metrics)
    fold_peak_mean_std = _aggregate_fold_metrics(fold_peak_diag)

    pooled_metrics = compute_metrics(
        preds=preds_all,
        labels=y_test_all,
        cutoff=cfg.cutoff,
        task_type=cfg.task_type,
        probs=probs_all,
        y_std_pred=std_pred_all,
        q05=q05_all,
        q95=q95_all,
        taus=ref_taus,
        delta_tau=ref_delta_tau,
    )
    pooled_mdd_auc = _roc_auc(mdd_bin_arr.astype(np.int64), preds_all.numpy().astype(np.float64))

    print("\n" + "=" * 80)
    print(
        f">>> [CMDC 5-Fold Mean±Std @ Last Ep {cfg.epochs:03d}]: "
        f"{_fmt_mean_std_metrics(fold_last_mean_std)}"
    )
    print(
        f">>> [CMDC Pooled Test @ Last Ep {cfg.epochs:03d}] (N_pooled={n_pooled}, unique={n_unique_test}): "
        f"{_fmt_eval_metrics(pooled_metrics, cfg.task_type)} | MDD_AUC={pooled_mdd_auc:.4f}"
    )


    sub_vis = _compute_subgroup_summary(
        mask=has_visual_arr,
        preds_all=preds_all,
        y_test_all=y_test_all,
        probs_all=probs_all,
        std_pred_all=std_pred_all,
        q05_all=q05_all,
        q95_all=q95_all,
        w_sub_all=w_sub_all,
        mdd_bin=mdd_bin_arr,
        active_mods=active_mods,
        cutoff=cfg.cutoff,
        taus=ref_taus,
        delta_tau=ref_delta_tau,
    )
    sub_novis = _compute_subgroup_summary(
        mask=~has_visual_arr,
        preds_all=preds_all,
        y_test_all=y_test_all,
        probs_all=probs_all,
        std_pred_all=std_pred_all,
        q05_all=q05_all,
        q95_all=q95_all,
        w_sub_all=w_sub_all,
        mdd_bin=mdd_bin_arr,
        active_mods=active_mods,
        cutoff=cfg.cutoff,
        taus=ref_taus,
        delta_tau=ref_delta_tau,
    )

    for tag, sg in [
        ("Complete Trimodal (has_visual=True)", sub_vis),
        ("Missing Visual (has_visual=False)", sub_novis),
    ]:
        if sg is None:
            continue
        w_str = ", ".join(f"{m}={sg['mean_w_sub'][m]:.4f}" for m in active_mods)
        print(
            f">>> [Subgroup {tag} | N={sg['count']}]: "
            f"{_fmt_eval_metrics(sg['metrics'], cfg.task_type)} | MDD_AUC={sg['mdd_auc']:.4f} | "
            f"mean(std_pred)={sg['mean_std_pred']:.4f} | PICP90={sg['metrics']['picp90']:.4f} | "
            f"mean(w_sub)=({w_str})"
        )


    print(
        f">>> [CMDC 5-Fold Mean±Std [Peak - Diagnostic Only]]: "
        f"{_fmt_mean_std_metrics(fold_peak_mean_std)}"
    )
    print("=" * 80)

    npz_payload = {
        "fold_ids": fold_ids,
        "pids": pids_arr,
        "has_visual": has_visual_arr,
        "mdd_binary": mdd_bin_arr,
        "y_test_all": y_test_all.numpy(),
        "preds_all": preds_all.numpy(),
        "probs_all": probs_all.numpy(),
        "std_pred_all": std_pred_all.numpy(),
        "q05_all": q05_all.numpy(),
        "q95_all": q95_all.numpy(),
        "w_sub_all": w_sub_all.numpy(),
        "w_sub_lat_all": w_sub_lat_all.numpy(),
        "syn_ratio_all": syn_ratio_all.numpy(),
        "w_sub_lat": w_sub_lat_all.numpy(),
        "syn_ratio": syn_ratio_all.numpy(),
    }
    np.savez(out_dir / "predictions.npz", **npz_payload)

    oof_payload = {
        "fold_ids": fold_ids,
        "has_visual": has_visual_arr,
        "mdd_binary": mdd_bin_arr,
        "pids": pids_arr.astype(str),
        "y_true": y_test_all.numpy(),
        "y_pred": preds_all.numpy(),
        "probs": probs_all.numpy(),
        "logits": logits_all.numpy(),
        "y_std_pred": std_pred_all.numpy(),
        "sigma_total": sigma_total_all.numpy(),
        "y_std_target": np.asarray(float(y_std_target_per_sample.mean()), dtype=np.float32),
        "y_std_target_per_sample": y_std_target_per_sample,
        "var_alea": var_alea_all.numpy(),
        "var_disagree": var_disagree_all.numpy(),
        "q05": q05_all.numpy(),
        "q95": q95_all.numpy(),
        "w_sub": w_sub_all.numpy(),
        "w_sub_lat": w_sub_lat_all.numpy(),
        "syn_ratio": syn_ratio_all.numpy(),
        "delta_syn_abs": delta_syn_abs_all.numpy(),
    }
    np.savez(out_dir / "oof_test_last.npz", **oof_payload)

    if cfg.save_nested_cal:
        _run_nested_conformal(subs=subs, folds=folds, cfg=cfg, out_dir=out_dir)

    metrics_payload: Dict[str, Any] = {
        "config": asdict(cfg),
        "fold_split_summary": fold_split_summary,
        "fold_last_mean_std": fold_last_mean_std,
        "folds_last": fold_last_metrics,
        "pooled_test_last": {
            "epoch": cfg.epochs,
            "n_pooled": n_pooled,
            "n_unique_subjects": n_unique_test,
            "mdd_auc": float(pooled_mdd_auc),
            **pooled_metrics,
        },
        "subgroups_last": {
            "has_visual_true": sub_vis,
            "has_visual_false": sub_novis,
        },
        "pooled_predictions": {
            "fold_ids": fold_ids,
            "pids": pids_arr,
            "has_visual": has_visual_arr,
            "y_test_all": y_test_all.numpy(),
            "preds_all": preds_all.numpy(),
            "std_pred_all": std_pred_all.numpy(),
            "q05_all": q05_all.numpy(),
            "q95_all": q95_all.numpy(),
            "w_sub_all": w_sub_all.numpy(),
        },
        "folds_peak_diagnostic_only": fold_peak_diag,
        "fold_peak_mean_std_diagnostic_only": fold_peak_mean_std,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(_to_json_safe(metrics_payload), f, indent=2, ensure_ascii=False)

    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Train CP-DML on {DATASET_NAME} (Official 5-Fold CV)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--feat_dropout", type=float, default=0.45)
    parser.add_argument("--modality_dropout", type=float, default=0.15)
    parser.add_argument("--mods", type=str, default=None)
    parser.add_argument(
        "--split_mode",
        type=str,
        default="official",
        choices=["official", "stratified"],
        help="5-fold split mode: official (default, 5FoldSplitInfo.xlsx) or stratified",
    )
    parser.add_argument(
        "--split_csv_dir",
        type=str,
        default=None,
        help="Path to official split root or 5FoldSplitInfo.xlsx (default: ./raw_data/CMDC)",
    )
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument(
        "--ablation",
        type=str,
        default="none",
        choices=["none", "no_upool", "no_corr", "no_rel", "no_synergy", "plus_synergy", "no_tmre", "no_struct", "no_mte", "no_rcf", "no_jsc"],
    )
    parser.add_argument("--use_synergy", action="store_true")
    parser.add_argument("--freeze_tau_net", action="store_true")
    parser.add_argument("--freeze_delta_L", action="store_true")
    parser.add_argument("--uni_weight", type=float, default=UNI_WEIGHT)
    parser.add_argument("--prox_weight", type=float, default=PROX_WEIGHT)
    parser.add_argument("--ccc_weight", type=float, default=0.0)
    parser.add_argument("--is_scale", type=float, default=IS_SCALE)
    parser.add_argument("--dl_scale", type=float, default=DL_SCALE)
    parser.add_argument("--uni_schedule", type=str, default=UNI_SCHEDULE, choices=["constant", "cosine"])
    parser.add_argument("--no_rbf", action="store_true")
    parser.add_argument("--no_tp_ker", action="store_true")
    parser.add_argument("--select_metric", type=str, default="proper", choices=["proper", "legacy", "val_loss"])
    parser.add_argument("--save_nested_cal", action="store_true")
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CPDMLConfig(
        ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir is not None else OUTPUT_DIR,
        split_csv_dir=Path(args.split_csv_dir) if args.split_csv_dir is not None else SPLIT_CSV_DIR,
        mods=_parse_mods(args.mods),
        split_mode=str(args.split_mode),
        split_seed=int(args.split_seed),
        seed=int(args.seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        feat_dropout=float(args.feat_dropout),
        modality_dropout=float(args.modality_dropout),
        ablation=normalize_ablation(args.ablation),
        use_synergy=bool(args.use_synergy),
        freeze_tau_net=bool(args.freeze_tau_net),
        freeze_delta_L=bool(args.freeze_delta_L),
        uni_weight=float(args.uni_weight),
        prox_weight=float(args.prox_weight),
        ccc_weight=float(args.ccc_weight),
        is_scale=float(args.is_scale),
        dl_scale=float(args.dl_scale),
        uni_schedule=str(args.uni_schedule),
        allow_rbf=(ALLOW_RBF and not bool(args.no_rbf)),
        allow_tp=(ALLOW_TP and not bool(args.no_tp_ker)),
        select_metric=str(args.select_metric),
        save_nested_cal=bool(args.save_nested_cal),
        device=str(args.device),
    )
    run_pipeline(cfg)


PMDDConfig = CPDMLConfig


if __name__ == "__main__":
    main()
