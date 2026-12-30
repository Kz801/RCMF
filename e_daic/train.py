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

from dataset import build_dataloader, compute_fold_stats, load_e_daic_data
from model import CPDMLLoss, CPDMLNet, normalize_ablation


DATASET_NAME = "E-DAIC (AVEC 2019)"
DATA_CACHE_DIR = PROJECT_ROOT / "data" / "e_daic"
SPLIT_CSV_DIR: Optional[Path] = PROJECT_ROOT / "raw_data" / "E-DAIC" / "labels"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "e_daic"
TURNS_SUBDIR = "pt_cache_turns_clean"
MODS: Tuple[str, ...] = ("text", "audio", "visual")
TASK_TYPE = "regression"
DEV_SPLIT_NAME = "Dev"
Y_MIN = 0.0
Y_MAX = 24.0
NUM_THRESHOLDS = 24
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


def _save_eval_npz(path: Path, bundle: dict, extra: Optional[Dict[str, Any]] = None) -> None:
    payload: Dict[str, Any] = {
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
    if extra:
        payload.update(extra)
    np.savez(path, **payload)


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
        if task_type == "binary":
            return {
                "has_labels": False,
                "auc": nan,
                "f1": nan,
                "macro_f1": nan,
                "acc": nan,
                "brier": nan,
                "ece": nan,
                "nll": nan,
                "val_logscore": nan,
            }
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

    y_score = preds_f.numpy().astype(np.float64)
    y_true = labels_f.numpy().astype(np.float64)

    val_logscore = float("nan")
    if logits is not None and taus is not None:
        logits_f = logits.detach().cpu().float()
        taus_f = taus.detach().cpu().float().view(-1)
        t_k_t = (labels_f.unsqueeze(-1) >= taus_f.unsqueeze(0)).to(logits_f.dtype)
        if task_type == "binary":
            val_logscore = float(F.binary_cross_entropy_with_logits(logits_f, t_k_t).mean().item())
        elif delta_tau_tilde is not None:
            bce_k = F.binary_cross_entropy_with_logits(logits_f, t_k_t, reduction="none")
            val_logscore = float((0.5 * float(delta_tau_tilde)) * bce_k.sum(dim=-1).mean().item())

    if task_type == "binary":
        y_bin = (y_true >= 0.5).astype(np.int64)
        y_pred = (y_score >= 0.5).astype(np.int64)
        tp = int(((y_pred == 1) & (y_bin == 1)).sum())
        tn = int(((y_pred == 0) & (y_bin == 0)).sum())
        fp = int(((y_pred == 1) & (y_bin == 0)).sum())
        fn = int(((y_pred == 0) & (y_bin == 1)).sum())

        acc = float((tp + tn) / max(len(y_bin), 1))
        f1_pos = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1_neg = float((2 * tn) / (2 * tn + fn + fp)) if (2 * tn + fn + fp) > 0 else 0.0
        macro_f1 = 0.5 * (f1_pos + f1_neg)
        brier = float(np.mean((y_score - y_bin.astype(np.float64)) ** 2))
        auc = _roc_auc(y_bin, y_score)


        p_clip = np.clip(y_score, 0.0, 1.0)
        bin_edges = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        n_total = max(len(p_clip), 1)
        for b_idx in range(10):
            lo, hi = bin_edges[b_idx], bin_edges[b_idx + 1]
            in_bin = (p_clip >= lo) & (p_clip <= hi) if b_idx == 0 else (p_clip > lo) & (p_clip <= hi)
            cnt = int(in_bin.sum())
            if cnt > 0:
                ece += (float(cnt) / float(n_total)) * abs(float(y_bin[in_bin].mean()) - float(p_clip[in_bin].mean()))

        p_eps = np.clip(y_score, 1e-7, 1.0 - 1e-7)
        y_bin_f = y_bin.astype(np.float64)
        nll = float(-np.mean(y_bin_f * np.log(p_eps) + (1.0 - y_bin_f) * np.log(1.0 - p_eps)))
        return {
            "has_labels": True,
            "auc": auc,
            "f1": f1_pos,
            "macro_f1": macro_f1,
            "acc": acc,
            "brier": brier,
            "ece": float(ece),
            "nll": nll,
            "val_logscore": val_logscore,
        }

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


def _fmt_eval_metrics(metrics: dict, task_type: str) -> str:
    if task_type == "binary":
        return (
            f"AUC={metrics['auc']:.4f} F1={metrics['f1']:.4f} "
            f"mF1={metrics['macro_f1']:.4f} Acc={metrics['acc']:.4f} "
            f"Brier={metrics['brier']:.4f} ECE={metrics['ece']:.4f} NLL={metrics['nll']:.4f}"
        )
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
    prefix = f"[{split_tag}]".ljust(6)
    if task_type == "binary":
        tr_str = f"Loss={tr_loss:.4f} AUC={tr_metrics['auc']:.4f}"
    else:
        tr_str = f"Loss={tr_loss:.4f} CCC={tr_metrics['ccc']:.4f}"
    return f"{prefix} Ep {epoch:03d}/{total_epochs:03d} | Tr {tr_str} | {ev_name} {_fmt_eval_metrics(ev_metrics, task_type)}{star}"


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


def _run_stage_training(
    tr_subs: List[dict],
    tr_idx: List[int],
    ev_subs: List[dict],
    ev_idx: List[int],
    stats: Dict[str, dict],
    cfg: CPDMLConfig,
    split_tag: str,
    ev_name: str,
    lock_epoch: Optional[int] = None,
    lock_epoch_val_loss: Optional[int] = None,
) -> dict:

    set_seed(cfg.seed)
    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    active_mods = tuple(cfg.mods)
    is_multimodal = len(active_mods) > 1
    dims = {m: int(stats[m]["out_dim"]) for m in active_mods}

    tr_loader = build_dataloader(
        tr_subs,
        tr_idx,
        stats=stats,
        clip_z=cfg.clip_z,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        mods=active_mods,
    )
    ev_loader = build_dataloader(
        ev_subs,
        ev_idx,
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

    y_tr_all = torch.tensor([float(tr_subs[i]["y"]) for i in tr_idx], device=device, dtype=torch.float32)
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
    best_eval: Optional[dict] = None
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None

    best_val_loss_score = -float("inf")
    best_val_loss_epoch = 1
    best_val_loss_metrics: Optional[dict] = None

    locked_metrics: Optional[dict] = None
    locked_eval: Optional[dict] = None
    locked_state_dict: Optional[Dict[str, torch.Tensor]] = None
    locked_val_loss_metrics: Optional[dict] = None

    last_metrics: Optional[dict] = None
    last_eval: Optional[dict] = None
    ev_labels = torch.zeros(0, dtype=torch.float32)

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
            pred_log = pred_tr.detach()
            if cfg.task_type != "binary":
                pred_log = pred_log.clamp(float(model.y_min), float(model.y_max))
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
        ev_metrics, ev_bundle = evaluate_loader(model, ev_loader, active_mods, cfg, device)
        ev_labels = ev_bundle["labels"]

        eligible = (not is_multimodal) or (epoch > cfg.warmup_epochs) or (cfg.epochs <= cfg.warmup_epochs)
        score = _primary_score(ev_metrics, cfg.task_type, select_metric=cfg.select_metric)
        refreshed = False
        if eligible and not math.isnan(score) and score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = ev_metrics
            best_eval = _clone_bundle(ev_bundle)
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            refreshed = True

        vl_score = _primary_score(ev_metrics, cfg.task_type, select_metric="val_loss")
        if eligible and not math.isnan(vl_score) and vl_score > best_val_loss_score:
            best_val_loss_score = vl_score
            best_val_loss_epoch = epoch
            best_val_loss_metrics = ev_metrics

        if lock_epoch is not None and epoch == int(lock_epoch):
            locked_metrics = ev_metrics
            locked_eval = _clone_bundle(ev_bundle)
            locked_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if lock_epoch_val_loss is not None and epoch == int(lock_epoch_val_loss):
            locked_val_loss_metrics = ev_metrics

        last_metrics = ev_metrics
        last_eval = _clone_bundle(ev_bundle)
        print(
            _fmt_epoch_line(
                split_tag=split_tag,
                epoch=epoch,
                total_epochs=cfg.epochs,
                tr_loss=avg_loss,
                tr_metrics=tr_metrics,
                ev_name=ev_name,
                ev_metrics=ev_metrics,
                task_type=cfg.task_type,
                is_best=refreshed,
            )
        )

    last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state_dict is None:
        best_epoch = cfg.epochs
        best_metrics = last_metrics
        best_eval = _clone_bundle(last_eval)
        best_state_dict = copy.deepcopy(last_state_dict)
    if best_val_loss_metrics is None:
        best_val_loss_epoch = cfg.epochs
        best_val_loss_metrics = last_metrics

    return {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_eval": best_eval,
        "best_preds": best_eval["preds"],
        "best_std_pred": best_eval["std_pred"],
        "best_q05": best_eval["q05"],
        "best_q95": best_eval["q95"],
        "best_w_sub": best_eval["w_sub"],
        "best_w_sub_lat": best_eval["w_sub_lat"],
        "best_syn_ratio": best_eval["syn_ratio"],
        "best_state_dict": best_state_dict,
        "best_val_loss_epoch": best_val_loss_epoch,
        "best_val_loss_metrics": best_val_loss_metrics,
        "last_metrics": last_metrics,
        "last_eval": last_eval,
        "last_preds": last_eval["preds"],
        "last_std_pred": last_eval["std_pred"],
        "last_q05": last_eval["q05"],
        "last_q95": last_eval["q95"],
        "last_w_sub": last_eval["w_sub"],
        "last_state_dict": last_state_dict,
        "locked_metrics": locked_metrics,
        "locked_eval": locked_eval,
        "locked_preds": locked_eval["preds"] if locked_eval is not None else None,
        "locked_std_pred": locked_eval["std_pred"] if locked_eval is not None else None,
        "locked_q05": locked_eval["q05"] if locked_eval is not None else None,
        "locked_q95": locked_eval["q95"] if locked_eval is not None else None,
        "locked_w_sub": locked_eval["w_sub"] if locked_eval is not None else None,
        "locked_w_sub_lat": locked_eval["w_sub_lat"] if locked_eval is not None else None,
        "locked_syn_ratio": locked_eval["syn_ratio"] if locked_eval is not None else None,
        "locked_state_dict": locked_state_dict,
        "locked_val_loss_metrics": locked_val_loss_metrics,
        "labels": ev_labels,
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


def run_pipeline(cfg: CPDMLConfig) -> dict:
    train_dev_subs, test_subs = load_e_daic_data(
        str(cfg.cache_dir),
        str(cfg.split_csv_dir) if cfg.split_csv_dir is not None else None,
        turns_subdir=cfg.turns_subdir,
    )
    tr_idx = [i for i, s in enumerate(train_dev_subs) if s["split"] == "train"]
    dev_idx = [i for i, s in enumerate(train_dev_subs) if s["split"] == "dev"]
    active_mods = tuple(cfg.mods)
    raw_dims = {m: int(train_dev_subs[0][m].shape[1]) for m in active_mods}

    print(
        f"[{cfg.dataset_name}] Train={len(tr_idx)} {DEV_SPLIT_NAME}={len(dev_idx)} Test={len(test_subs)} | "
        f"Mods=" + ", ".join(f"{m}:{raw_dims[m]}" for m in active_mods)
    )
    print(
        f"[Config] seed={cfg.seed} epochs={cfg.epochs} bs={cfg.batch_size} lr={cfg.lr:g} wd={cfg.weight_decay:g} "
        f"fdrop={cfg.feat_dropout:g} mdrop={cfg.modality_dropout:g} ablation={cfg.ablation} "
        f"d_lat={cfg.d_lat} cvar_alpha={cfg.cvar_alpha:g} warmup={cfg.warmup_epochs} "
        f"uni_w={cfg.uni_weight:g}({cfg.uni_schedule}) prox_w={cfg.prox_weight:g} ccc_w={cfg.ccc_weight:g} "
        f"is_s={cfg.is_scale:g} dl_s={cfg.dl_scale:g} rbf={cfg.allow_rbf} tp={cfg.allow_tp} "
        f"use_synergy={cfg.use_synergy} freeze_tau_net={cfg.freeze_tau_net} freeze_delta_L={cfg.freeze_delta_L}"
    )


    train_stats = compute_fold_stats(
        train_dev_subs,
        tr_idx,
        clip_z=cfg.clip_z,
        mods=active_mods,
        d_lat=cfg.d_lat,
        allow_rbf=cfg.allow_rbf,
        allow_tp=cfg.allow_tp,
    )
    cfg.dims = {m: int(train_stats[m]["out_dim"]) for m in active_mods}
    print(
        "[Prior] Train tau0(w0): "
        + ", ".join(
            f"{m}={train_stats['tau0_prior'][m]:.3f}({train_stats['oos_prior'][m]:.3f})"
            for m in active_mods
        )
    )
    if len(active_mods) >= 2 and "err_corr" in train_stats:
        rc_tr = train_stats["err_corr"]
        print(
            "[Prior] Train LW err_corr: "
            + ", ".join(
                f"({active_mods[i]},{active_mods[j]})={float(rc_tr[i, j].item()):.3f}"
                for i in range(len(active_mods))
                for j in range(i + 1, len(active_mods))
            )
        )

    dev_res = _run_stage_training(
        tr_subs=train_dev_subs,
        tr_idx=tr_idx,
        ev_subs=train_dev_subs,
        ev_idx=dev_idx,
        stats=train_stats,
        cfg=cfg,
        split_tag=DEV_SPLIT_NAME,
        ev_name=DEV_SPLIT_NAME,
    )
    best_dev_ep = int(dev_res["best_epoch"])
    best_val_loss_dev_ep = int(dev_res["best_val_loss_epoch"])
    print(f">>> Best {DEV_SPLIT_NAME} @ Ep {best_dev_ep:03d}: {_fmt_eval_metrics(dev_res['best_metrics'], cfg.task_type)}")
    print(f">>> Stage 1 {DEV_SPLIT_NAME} @ Last Ep {cfg.epochs:03d} [Zero-Leakage Cal]: {_fmt_eval_metrics(dev_res['last_metrics'], cfg.task_type)}")

    out_dir = Path(cfg.ckpt_dir) / f"seed{cfg.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": dev_res["best_state_dict"],
            "epoch": best_dev_ep,
            "stats": _to_cpu_tree(train_stats),
            "metrics": _to_json_safe(dev_res["best_metrics"]),
            "config": _to_json_safe(asdict(cfg)),
        },
        out_dir / "best_dev.pt",
    )
    torch.save(
        {
            "state_dict": dev_res["last_state_dict"],
            "epoch": cfg.epochs,
            "stats": _to_cpu_tree(train_stats),
            "metrics": _to_json_safe(dev_res["last_metrics"]),
            "config": _to_json_safe(asdict(cfg)),
        },
        out_dir / "stage1_last.pt",
    )
    _save_eval_npz(out_dir / "stage1_dev_last.npz", dev_res["last_eval"])

    stage1_test_metrics: Optional[dict] = None
    if test_subs:
        device_s1 = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        is_multimodal_s1 = len(active_mods) > 1
        s1_model = CPDMLNet(
            dims=cfg.dims,
            d_lat=cfg.d_lat,
            feat_dropout=cfg.feat_dropout,
            modality_dropout=cfg.modality_dropout if is_multimodal_s1 else 0.0,
            task_type=cfg.task_type,
            y_min=cfg.y_min,
            y_max=cfg.y_max,
            num_thresholds=cfg.num_thresholds,
            cvar_alpha=cfg.cvar_alpha,
            ablation=cfg.ablation,
            use_synergy=cfg.use_synergy,
        ).to(device_s1)
        s1_model.load_init_bases(train_stats, allow_rbf=cfg.allow_rbf, allow_tp=cfg.allow_tp)
        s1_model.load_state_dict(dev_res["last_state_dict"])
        s1_test_loader = build_dataloader(
            test_subs,
            list(range(len(test_subs))),
            stats=train_stats,
            clip_z=cfg.clip_z,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
            mods=active_mods,
        )
        stage1_test_metrics, stage1_test_bundle = evaluate_loader(
            s1_model, s1_test_loader, active_mods, cfg, device_s1
        )
        _save_eval_npz(out_dir / "stage1_test_last.npz", stage1_test_bundle)
        print(
            f">>> Stage 1 Test @ Last Ep {cfg.epochs:03d} [Zero-Leakage]: "
            f"{_fmt_eval_metrics(stage1_test_metrics, cfg.task_type)}"
        )

    npz_payload = {
        "y_dev": dev_res["labels"].numpy(),
        "dev_preds": dev_res["best_preds"].numpy(),
        "dev_std_pred": dev_res["best_std_pred"].numpy(),
        "dev_q05": dev_res["best_q05"].numpy(),
        "dev_q95": dev_res["best_q95"].numpy(),
        "dev_w_sub": dev_res["best_w_sub"].numpy(),
        "dev_w_sub_lat": dev_res["best_w_sub_lat"].numpy(),
        "dev_syn_ratio": dev_res["best_syn_ratio"].numpy(),
        "std_pred": dev_res["best_std_pred"].numpy(),
        "q05": dev_res["best_q05"].numpy(),
        "q95": dev_res["best_q95"].numpy(),
        "w_sub": dev_res["best_w_sub"].numpy(),
        "w_sub_lat": dev_res["best_w_sub_lat"].numpy(),
        "syn_ratio": dev_res["best_syn_ratio"].numpy(),
    }
    metrics_payload: Dict[str, Any] = {
        "config": asdict(cfg),
        "stage1_dev_last": {"epoch": cfg.epochs, **dev_res["last_metrics"]},
        "stage1_test_last": ({"epoch": cfg.epochs, **stage1_test_metrics} if stage1_test_metrics is not None else None),
        "best_dev": {"epoch": best_dev_ep, **dev_res["best_metrics"]},
        "best_dev_val_loss": {"epoch": best_val_loss_dev_ep, **dev_res["best_val_loss_metrics"]},
        "test_at_best_dev_ep": None,
        "test_at_best_val_loss_ep": None,
        "test_last": None,
        "best_test": None,
    }


    if not test_subs:
        print(f"No independent Test split found for {cfg.dataset_name}; skipping Stage 2 (Train+{DEV_SPLIT_NAME} -> Test).")
    else:
        merged_idx = tr_idx + dev_idx
        test_idx = list(range(len(test_subs)))
        merged_stats = compute_fold_stats(
            train_dev_subs,
            merged_idx,
            clip_z=cfg.clip_z,
            mods=active_mods,
            d_lat=cfg.d_lat,
            allow_rbf=cfg.allow_rbf,
            allow_tp=cfg.allow_tp,
        )
        print(
            f"[Prior] Train+{DEV_SPLIT_NAME} tau0(w0): "
            + ", ".join(
                f"{m}={merged_stats['tau0_prior'][m]:.3f}({merged_stats['oos_prior'][m]:.3f})"
                for m in active_mods
            )
        )
        if len(active_mods) >= 2 and "err_corr" in merged_stats:
            rc_mg = merged_stats["err_corr"]
            print(
                f"[Prior] Train+{DEV_SPLIT_NAME} LW err_corr: "
                + ", ".join(
                    f"({active_mods[i]},{active_mods[j]})={float(rc_mg[i, j].item()):.3f}"
                    for i in range(len(active_mods))
                    for j in range(i + 1, len(active_mods))
                )
            )
        test_res = _run_stage_training(
            tr_subs=train_dev_subs,
            tr_idx=merged_idx,
            ev_subs=test_subs,
            ev_idx=test_idx,
            stats=merged_stats,
            cfg=cfg,
            split_tag="Test",
            ev_name="Test",
            lock_epoch=best_dev_ep,
            lock_epoch_val_loss=best_val_loss_dev_ep,
        )
        best_test_ep = int(test_res["best_epoch"])
        print(f">>> Test @ Best-{DEV_SPLIT_NAME} Ep ({best_dev_ep:03d}) [Zero-Leakage]: {_fmt_eval_metrics(test_res['locked_metrics'], cfg.task_type)}")
        print(f">>> Test @ Last Ep ({cfg.epochs:03d}) [Zero-Leakage]: {_fmt_eval_metrics(test_res['last_metrics'], cfg.task_type)}")
        print(f">>> Best Test @ Ep ({best_test_ep:03d}) [Peak]: {_fmt_eval_metrics(test_res['best_metrics'], cfg.task_type)}")

        torch.save(
            {
                "state_dict": test_res["locked_state_dict"],
                "epoch": best_dev_ep,
                "stats": _to_cpu_tree(merged_stats),
                "metrics": _to_json_safe(test_res["locked_metrics"]),
                "config": _to_json_safe(asdict(cfg)),
            },
            out_dir / "final_test.pt",
        )
        torch.save(
            {
                "state_dict": test_res["last_state_dict"],
                "epoch": cfg.epochs,
                "stats": _to_cpu_tree(merged_stats),
                "metrics": _to_json_safe(test_res["last_metrics"]),
                "config": _to_json_safe(asdict(cfg)),
            },
            out_dir / "test_last.pt",
        )
        torch.save(
            {
                "state_dict": test_res["best_state_dict"],
                "epoch": best_test_ep,
                "stats": _to_cpu_tree(merged_stats),
                "metrics": _to_json_safe(test_res["best_metrics"]),
                "config": _to_json_safe(asdict(cfg)),
            },
            out_dir / "best_test.pt",
        )
        _save_eval_npz(out_dir / "stage2_test_last.npz", test_res["last_eval"])

        npz_payload.update({
            "y_test": test_res["labels"].numpy(),
            "test_preds_at_best_dev_ep": test_res["locked_preds"].numpy(),
            "test_preds_last": test_res["last_preds"].numpy(),
            "test_preds_best": test_res["best_preds"].numpy(),
            "test_std_pred_at_best_dev_ep": test_res["locked_std_pred"].numpy(),
            "test_q05_at_best_dev_ep": test_res["locked_q05"].numpy(),
            "test_q95_at_best_dev_ep": test_res["locked_q95"].numpy(),
            "test_w_sub_at_best_dev_ep": test_res["locked_w_sub"].numpy(),
            "test_w_sub_lat_at_best_dev_ep": test_res["locked_w_sub_lat"].numpy(),
            "test_syn_ratio_at_best_dev_ep": test_res["locked_syn_ratio"].numpy(),
            "test_std_pred_last": test_res["last_std_pred"].numpy(),
            "test_q05_last": test_res["last_q05"].numpy(),
            "test_q95_last": test_res["last_q95"].numpy(),
            "test_w_sub_last": test_res["last_w_sub"].numpy(),
            "test_std_pred_best": test_res["best_std_pred"].numpy(),
            "test_q05_best": test_res["best_q05"].numpy(),
            "test_q95_best": test_res["best_q95"].numpy(),
            "test_w_sub_best": test_res["best_w_sub"].numpy(),
            "std_pred": test_res["locked_std_pred"].numpy(),
            "q05": test_res["locked_q05"].numpy(),
            "q95": test_res["locked_q95"].numpy(),
            "w_sub": test_res["locked_w_sub"].numpy(),
            "w_sub_lat": test_res["locked_w_sub_lat"].numpy(),
            "syn_ratio": test_res["locked_syn_ratio"].numpy(),
        })
        metrics_payload["test_at_best_dev_ep"] = {"epoch": best_dev_ep, **test_res["locked_metrics"]}
        metrics_payload["test_at_best_val_loss_ep"] = (
            {"epoch": best_val_loss_dev_ep, **test_res["locked_val_loss_metrics"]}
            if test_res["locked_val_loss_metrics"] is not None
            else None
        )
        metrics_payload["test_last"] = {"epoch": cfg.epochs, **test_res["last_metrics"]}
        metrics_payload["best_test"] = {"epoch": best_test_ep, **test_res["best_metrics"]}

    np.savez(out_dir / "predictions.npz", **npz_payload)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(_to_json_safe(metrics_payload), f, indent=2, ensure_ascii=False)

    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Train CP-DML on {DATASET_NAME}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--feat_dropout", type=float, default=0.45)
    parser.add_argument("--modality_dropout", type=float, default=0.15)
    parser.add_argument("--mods", type=str, default=None)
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
    parser.add_argument("--ckpt_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = CPDMLConfig(
        ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir is not None else OUTPUT_DIR,
        mods=_parse_mods(args.mods),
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
        device=str(args.device),
    )
    run_pipeline(cfg)


PMDDConfig = CPDMLConfig


if __name__ == "__main__":
    main()
