import functools
import math
import os
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def _align_last_dim(t: torch.Tensor, expected_dim: int) -> torch.Tensor:

    cur_dim = t.size(-1)
    if cur_dim == expected_dim:
        return t
    if cur_dim < expected_dim:
        pad_shape = list(t.shape[:-1]) + [expected_dim - cur_dim]
        pad = torch.zeros(pad_shape, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=-1)
    return t[..., :expected_dim]


def _extract_valid_mask(item: dict, key: str, seq: torch.Tensor, k: int) -> torch.Tensor:

    if key in item and item[key] is not None:
        m = item[key].bool().view(-1)
        if m.numel() >= k:
            return m[:k]
        out = torch.zeros(k, dtype=torch.bool)
        out[:m.numel()] = m
        return out
    return seq[:k].abs().sum(dim=-1) > 1e-8


def _pid_sort_key(fname: str) -> Tuple[int, str]:
    stem = fname[:-10] if fname.endswith("_turns.pth") else fname
    try:
        return (0, f"{int(stem):08d}")
    except ValueError:
        return (1, stem)


def _read_dvlog_split_map(split_csv_dir: Optional[str]) -> Dict[str, str]:
    if not split_csv_dir:
        return {}
    candidates = [
        os.path.join(split_csv_dir, "labels.csv"),
        os.path.join(split_csv_dir, "dvlog-dataset", "labels.csv"),
    ]
    csv_path = next((p for p in candidates if os.path.exists(p)), None)
    if csv_path is None:
        return {}
    df = pd.read_csv(csv_path)
    out: Dict[str, str] = {}
    for _, row in df.iterrows():
        pid = str(row["index"]).strip()
        fold = str(row["fold"]).strip().lower()
        if fold in ("valid", "val", "dev", "validation"):
            out[pid] = "dev"
        elif fold in ("train", "tr"):
            out[pid] = "train"
        else:
            out[pid] = "test"
    return out


def load_dvlog_data(
    cache_dir: str,
    split_csv_dir: Optional[str] = None,
    turns_subdir: str = "pt_cache_turns_clean",
) -> Tuple[List[dict], List[dict]]:

    cand_primary = os.path.join(cache_dir, turns_subdir)
    cand_legacy = os.path.join(cache_dir, "pt_cache_turns")
    if os.path.isdir(cand_primary):
        turns_dir = cand_primary
    elif os.path.isdir(cand_legacy):
        turns_dir = cand_legacy
        print(f"Cache directory not found: {cand_primary}; falling back to: {turns_dir}")
    else:
        turns_dir = cache_dir
    print(f"[load_dvlog_data] Loading turn cache: {turns_dir}")

    if not os.path.isdir(turns_dir):
        raise FileNotFoundError(
            f"D-Vlog turn cache directory not found: {turns_dir}. Run d_vlog/preprocess_audio.py, "
            f"d_vlog/preprocess_visual.py, and d_vlog/preprocess_turns.py in order."
        )

    split_map = _read_dvlog_split_map(split_csv_dir)
    turn_files = sorted((f for f in os.listdir(turns_dir) if f.endswith("_turns.pth")), key=_pid_sort_key)
    train_dev, test = [], []

    for fname in turn_files:
        pth = os.path.join(turns_dir, fname)
        item = torch.load(pth, map_location="cpu", weights_only=False)
        if not isinstance(item, dict) or "audio_turns" not in item or "visual_turns" not in item:
            raise RuntimeError(
                f"Invalid D-Vlog turn cache ({pth}), missing audio_turns / visual_turns. "
                f"Re-run d_vlog/preprocess_turns.py."
            )

        pid = str(item.get("pid", fname[:-10]))
        raw_split = split_map.get(pid, str(item.get("split", "train"))).strip().lower()
        if raw_split in ("val", "valid", "validation", "dev"):
            split = "dev"
        elif raw_split in ("train", "tr"):
            split = "train"
        else:
            split = "test"

        a_seq = torch.nan_to_num(item["audio_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        if a_seq.dim() == 1:
            a_seq = a_seq.unsqueeze(0)
        v_seq = torch.nan_to_num(item["visual_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        if v_seq.dim() == 1:
            v_seq = v_seq.unsqueeze(0)

        k = min(a_seq.size(0), v_seq.size(0))
        if k == 0:
            continue

        a_val = _extract_valid_mask(item, "audio_valid", a_seq, k)
        v_val = _extract_valid_mask(item, "visual_valid", v_seq, k)

        a_seq = a_seq[:k] * a_val.unsqueeze(-1).float()
        v_seq = v_seq[:k] * v_val.unsqueeze(-1).float()

        y_raw = float(item["label"].item() if torch.is_tensor(item["label"]) else item["label"])
        y_bin = 1.0 if y_raw >= 0.5 else 0.0

        rec = {
            "pid": pid,
            "audio": a_seq,
            "visual": v_seq,
            "audio_valid": a_val,
            "visual_valid": v_val,
            "y": y_bin,
            "split": split,
        }
        if split in ("train", "dev"):
            train_dev.append(rec)
        else:
            test.append(rec)

    all_recs = train_dev + test
    if all_recs:
        for mod in ("audio", "visual"):
            ref_dim = max((int(r[mod].size(1)) for r in all_recs), default=0)
            if ref_dim > 0:
                for r in all_recs:
                    if r[mod].size(1) != ref_dim:
                        r[mod] = _align_last_dim(r[mod], ref_dim) * r[f"{mod}_valid"].unsqueeze(-1).float()

    return train_dev, test


load_pure_seq_data = load_dvlog_data


def _lin_ccc_1d(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:

    p = pred.detach().double().view(-1)
    t = target.detach().double().view(-1)
    if p.numel() < 2 or t.numel() != p.numel():
        return 0.0
    pm = p.mean()
    tm = t.mean()
    pv = ((p - pm) ** 2).mean()
    tv = ((t - tm) ** 2).mean()
    cov = ((p - pm) * (t - tm)).mean()
    denom = pv + tv + (pm - tm) ** 2 + eps
    val = float((2.0 * cov / denom).item())
    return 0.0 if (math.isnan(val) or math.isinf(val)) else val


def _safe_zscore(
    x_f: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    clip_z: float,
) -> torch.Tensor:

    valid_dim = sd > 1e-5
    safe_sd = torch.where(valid_dim, sd, torch.ones_like(sd))
    z = torch.where(
        valid_dim,
        torch.clamp((x_f - mu) / safe_sd, -clip_z, clip_z),
        torch.zeros_like(x_f),
    )
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_subject_oas_components(
    X_sub_c: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:

    n_v, dim = int(X_sub_c.size(0)), int(X_sub_c.size(1))
    _, s, Vt = torch.linalg.svd(X_sub_c, full_matrices=False)
    evals = s.pow(2) / float(max(n_v, 1))
    tr_c = float(evals.sum().item())
    tr_c2 = float(evals.pow(2).sum().item())
    mu = tr_c / float(max(dim, 1))

    if mu <= 1e-12 or n_v <= 1 or dim <= 1:
        rho = 1.0
    else:
        num = (1.0 - 2.0 / float(dim)) * tr_c2 + tr_c * tr_c
        den = (float(n_v) + 1.0 - 2.0 / float(dim)) * (tr_c2 - (tr_c * tr_c) / float(dim))
        if den <= 1e-12 or (not math.isfinite(num)) or (not math.isfinite(den)):
            rho = 1.0
        else:
            rho = min(max(num / den, 0.0), 1.0)

    floor_val = max(1e-4 * mu, 1e-6)
    lam_sub = ((1.0 - rho) * evals + rho * mu).clamp(min=floor_val)
    lam_perp = max(rho * mu, floor_val)
    inv_sqrt_sub = torch.rsqrt(lam_sub)
    inv_sqrt_perp = 1.0 / math.sqrt(lam_perp)
    return Vt, inv_sqrt_sub, inv_sqrt_perp, rho


def _compute_analytic_loocv_on_matrix(
    subj_means: torch.Tensor,
    sub_valid: torch.Tensor,
    y_norm_tr: torch.Tensor,
) -> dict:

    n_tr = int(subj_means.size(0))
    n_dim = int(subj_means.size(1))
    n_v = int(sub_valid.sum().item()) if sub_valid.numel() > 0 else 0
    if n_tr == 0 or n_dim == 0 or n_v < 3:
        return {
            "loo_lambda": 1e6,
            "loo_r2": 0.0,
            "loo_ccc": 0.0,
            "loo_df": 0.0,
            "w_ridge_anchor": torch.zeros(n_dim, dtype=torch.float32),
            "loo_preds_norm": torch.zeros(n_tr, dtype=torch.float64),
        }

    X_v = subj_means[sub_valid].to(dtype=torch.float64)
    y_v = y_norm_tr[sub_valid].to(dtype=torch.float64)

    X_bar = X_v.mean(dim=0, keepdim=True)
    X_c = X_v - X_bar
    y_bar = y_v.mean()
    y_c = y_v - y_bar

    U, s, Vt = torch.linalg.svd(X_c, full_matrices=False)
    s2 = s.pow(2)
    lambdas = torch.logspace(-2.0, 6.0, steps=60, dtype=torch.float64)

    d = s2.unsqueeze(0) / (s2.unsqueeze(0) + lambdas.unsqueeze(1))
    Ut_y = U.T @ y_c

    y_hat = y_bar + (d * Ut_y.unsqueeze(0)) @ U.T
    H_diag = ((1.0 / float(n_v)) + (d @ (U.pow(2).T))).clamp(max=1.0 - 1e-6)

    e_loo = (y_v.unsqueeze(0) - y_hat) / (1.0 - H_diag)
    y_loo = y_v.unsqueeze(0) - e_loo
    mse_loo = e_loo.pow(2).mean(dim=1)

    best_g = int(torch.argmin(mse_loo).item())
    loo_lambda = float(lambdas[best_g].item())
    loo_mse = float(mse_loo[best_g].item())
    var_yv = float(y_v.var(unbiased=False).item())
    loo_r2 = 1.0 - loo_mse / max(var_yv, 1e-12)
    y_loo_best = y_loo[best_g]
    loo_ccc = _lin_ccc_1d(y_loo_best, y_v)
    loo_df = float(d[best_g].sum().item())

    if loo_r2 > 0.0:
        w_ridge = (Vt.T @ ((s / (s2 + loo_lambda)) * Ut_y)).float()
        w_ridge = torch.nan_to_num(w_ridge, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        w_ridge = torch.zeros(n_dim, dtype=torch.float32)

    loo_preds_norm = torch.zeros(n_tr, dtype=torch.float64)
    loo_preds_norm[sub_valid] = y_loo_best

    return {
        "loo_lambda": loo_lambda,
        "loo_r2": loo_r2,
        "loo_ccc": loo_ccc,
        "loo_df": loo_df,
        "w_ridge_anchor": w_ridge,
        "loo_preds_norm": loo_preds_norm,
    }


def _rbf_sq_dists(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    a2 = A.pow(2).sum(dim=1, keepdim=True)
    b2 = B.pow(2).sum(dim=1, keepdim=True).T
    return (a2 + b2 - 2.0 * (A @ B.T)).clamp(min=0.0)


def _fit_rbf_1mod_loocv(
    X_v: torch.Tensor,
    y_v: torch.Tensor,
    gam_grid: Tuple[float, ...] = (0.1, 0.2, 0.4, 0.8),
    alpha_grid: Optional[torch.Tensor] = None,
) -> dict:

    if alpha_grid is None:
        alpha_grid = torch.logspace(-1.5, 2.0, 20, dtype=torch.float64)
    n_v, dim = int(X_v.size(0)), int(X_v.size(1))
    X = X_v.to(dtype=torch.float64)
    y = y_v.to(dtype=torch.float64)
    y_bar = y.mean()
    yc = y - y_bar
    var_y = float(yc.pow(2).mean().item())
    d2 = _rbf_sq_dists(X, X) / max(float(dim), 1.0)
    best = (1e18, 0.2, 1.0, None, None)
    for g in gam_grid:
        K = torch.exp(-float(g) * d2)
        Kr = K.mean(dim=1, keepdim=True)
        Kc = K - Kr - K.mean(dim=0, keepdim=True) + K.mean()
        Kc = 0.5 * (Kc + Kc.T)
        evals, U = torch.linalg.eigh(Kc)
        evals = evals.clamp(min=0.0)
        Ut_y = U.T @ yc
        for al in alpha_grid:
            a = float(al.item())
            d = evals / (evals + a)
            yhat = y_bar + U @ (d * Ut_y)
            H_diag = (1.0 / float(n_v) + (U.pow(2) @ d)).clamp(max=1.0 - 1e-6)
            e_loo = (y - yhat) / (1.0 - H_diag)
            mse = float(e_loo.pow(2).mean().item())
            if mse < best[0]:
                best = (mse, float(g), a, (Kr, evals, U, Ut_y), y - e_loo)
    mse_b, g_b, a_b, (Kr_b, evals_b, U_b, Ut_y_b), y_loo = best
    r2 = 1.0 - mse_b / max(var_y, 1e-12)
    alpha_vec = U_b @ (Ut_y_b / (evals_b + a_b))
    alpha_vec = alpha_vec - alpha_vec.mean()
    bias_eff = float((y_bar - (alpha_vec * Kr_b.view(-1)).sum()).item())
    return {
        "loo_r2": float(r2),
        "gamma": float(g_b) / max(float(dim), 1.0),
        "alpha_reg": float(a_b),
        "dual_w": alpha_vec.float(),
        "bias": float(bias_eff),
        "loo_preds_norm": y_loo,
    }


def _fit_tp_rbf_loocv(
    X_list: List[torch.Tensor],
    y_norm: torch.Tensor,
    gam_grid: Tuple[float, ...] = (0.15, 0.3, 0.5, 0.8, 1.2),
    alpha_grid: Optional[torch.Tensor] = None,
) -> dict:

    if alpha_grid is None:
        alpha_grid = torch.logspace(-1.5, 1.5, 24, dtype=torch.float64)
    n = int(y_norm.numel())
    tot_d = float(sum(int(x.size(1)) for x in X_list))
    D2 = torch.zeros((n, n), dtype=torch.float64)
    for X in X_list:
        Xd = X.to(dtype=torch.float64)
        D2 = D2 + _rbf_sq_dists(Xd, Xd)
    D2 = D2 / max(tot_d, 1.0)
    y = y_norm.to(dtype=torch.float64)
    y_bar = y.mean()
    yc = y - y_bar
    var_y = float(yc.pow(2).mean().item())
    best = (1e18, 0.5, 1.0, None, None)
    for g in gam_grid:
        K = torch.exp(-float(g) * D2)
        Kr = K.mean(dim=1, keepdim=True)
        Kc = K - Kr - K.mean(dim=0, keepdim=True) + K.mean()
        Kc = 0.5 * (Kc + Kc.T)
        evals, U = torch.linalg.eigh(Kc)
        evals = evals.clamp(min=0.0)
        Ut_y = U.T @ yc
        for al in alpha_grid:
            a = float(al.item())
            d = evals / (evals + a)
            yhat = y_bar + U @ (d * Ut_y)
            H_diag = (1.0 / float(n) + (U.pow(2) @ d)).clamp(max=1.0 - 1e-6)
            e_loo = (y - yhat) / (1.0 - H_diag)
            mse = float(e_loo.pow(2).mean().item())
            if mse < best[0]:
                best = (mse, float(g), a, (Kr, evals, U, Ut_y), y - e_loo)
    mse_b, g_b, a_b, (Kr_b, evals_b, U_b, Ut_y_b), y_loo = best
    alpha_vec = U_b @ (Ut_y_b / (evals_b + a_b))
    alpha_vec = alpha_vec - alpha_vec.mean()
    bias = float((y_bar - (alpha_vec * Kr_b.view(-1)).sum()).item())
    return {
        "loo_r2": float(1.0 - mse_b / max(var_y, 1e-12)),
        "gamma": float(g_b) / max(tot_d, 1.0),
        "alpha": float(a_b),
        "centers_cat": torch.cat([x.to(dtype=torch.float32) for x in X_list], dim=1),
        "dual_w": alpha_vec.float(),
        "bias": float(bias),
        "loo_preds_norm": y_loo.float(),
    }


def _augment_adaptive_rkhs(
    stats: Dict[str, dict],
    subj_means_map: Dict[str, torch.Tensor],
    sub_valid_map: Dict[str, torch.Tensor],
    loo_r2s: Dict[str, float],
    loo_preds_map: Dict[str, torch.Tensor],
    y_norm_tr: torch.Tensor,
    mods: Tuple[str, ...],
    r2_floor: float,
    allow_rbf: bool = True,
    allow_tp: bool = True,
) -> bool:

    if not allow_rbf or y_norm_tr.numel() < 4:
        return False
    n_tr = int(y_norm_tr.numel())
    any_rbf = False
    all_rbf = len(mods) > 0
    for m in mods:
        dim = int(stats[m]["out_dim"])
        sv = sub_valid_map[m]
        n_v = int(sv.sum().item())
        if dim > 0 and n_v >= dim and n_v >= 4:
            fit = _fit_rbf_1mod_loocv(subj_means_map[m][sv], y_norm_tr[sv])
            r2_lin_best = max(float(loo_r2s.get(m, 0.0)), float(r2_floor))
            if math.isfinite(fit["loo_r2"]) and float(fit["loo_r2"]) > r2_lin_best:
                stats[m]["use_rbf"] = True
                stats[m]["rbf_centers"] = subj_means_map[m][sv].float()
                stats[m]["rbf_gamma"] = float(fit["gamma"])
                stats[m]["rbf_dual_anchor"] = fit["dual_w"]
                stats[m]["rbf_bias_anchor"] = float(fit["bias"])
                lp = torch.zeros(n_tr, dtype=torch.float64)
                lp[sv] = fit["loo_preds_norm"].to(dtype=torch.float64)
                stats[m]["rbf_loo_preds"] = lp.float()
                loo_r2s[m] = float(fit["loo_r2"])
                loo_preds_map[m] = lp
                any_rbf = True
            else:
                stats[m]["use_rbf"] = False
                all_rbf = False
        else:
            stats[m]["use_rbf"] = False
            all_rbf = False

    if allow_tp and all_rbf and len(mods) >= 2:
        tot_d = sum(int(stats[m]["out_dim"]) for m in mods)
        m_all = torch.stack([sub_valid_map[m] for m in mods], dim=0).all(dim=0)
        n_joint = int(m_all.sum().item())
        if tot_d > 0 and n_joint >= tot_d and n_joint >= 8:
            r2_ceil = max(1.0 - r2_floor, r2_floor + 1e-4)
            tau0_tmp = {}
            for m in mods:
                r2_raw = float(loo_r2s.get(m, 0.0))
                r2_t = min(max(r2_raw if math.isfinite(r2_raw) else r2_floor, r2_floor), r2_ceil)
                tau0_tmp[m] = r2_t / (1.0 - r2_t)
            t_sum = max(sum(tau0_tmp.values()), 1e-12)
            f_indep = sum((tau0_tmp[m] / t_sum) * loo_preds_map[m][m_all] for m in mods)
            ym = y_norm_tr[m_all]
            var_ym = float((ym - ym.mean()).pow(2).mean().item())
            r2_indep = 1.0 - float((ym - f_indep).pow(2).mean().item()) / max(var_ym, 1e-12)
            tp = _fit_tp_rbf_loocv([subj_means_map[m][m_all] for m in mods], ym)
            if math.isfinite(tp["loo_r2"]) and float(tp["loo_r2"]) > r2_indep + 0.005:
                res_loo = torch.zeros(n_tr, dtype=torch.float32)
                res_loo[m_all] = tp["loo_preds_norm"] - f_indep.float()
                tp_full = torch.zeros(n_tr, dtype=torch.float32)
                tp_full[m_all] = tp["loo_preds_norm"]
                stats["tp_ker"] = {
                    "use_tp": True,
                    "centers_cat": tp["centers_cat"],
                    "gamma": float(tp["gamma"]),
                    "dual_w": tp["dual_w"],
                    "bias": float(tp["bias"]),
                    "res_loo": res_loo,
                    "tp_loo_preds": tp_full,
                    "f_indep_weights": {m: float(tau0_tmp[m] / t_sum) for m in mods},
                    "r2_indep": float(r2_indep),
                    "r2_tp": float(tp["loo_r2"]),
                }
    return any_rbf


def compute_fold_stats(
    subs: List[dict],
    tr_idx: List[int],
    clip_z: float = 5.0,
    mods: Tuple[str, ...] = ("audio", "visual"),
    d_lat: int = 16,
    pairwise_err_corr: bool = True,
    allow_rbf: bool = True,
    allow_tp: bool = True,
) -> Dict[str, dict]:

    stats: Dict[str, dict] = {}

    if len(tr_idx) > 0:
        ys = torch.tensor([float(subs[i]["y"]) for i in tr_idx], dtype=torch.float64)
        ys = torch.nan_to_num(ys, nan=0.0, posinf=0.0, neginf=0.0)
        y_mean = float(ys.mean().item())
        y_std = 1.0 if ys.numel() <= 1 else float(ys.std(unbiased=False).clamp(min=1e-5).item())
        y_norm_tr = (ys - y_mean) / max(y_std, 1e-5)
    else:
        y_mean = 0.0
        y_std = 1.0
        y_norm_tr = torch.zeros(0, dtype=torch.float64)

    n_tr = len(tr_idx)
    r2_floor = 1.0 / max(float(n_tr), 2.0)
    loo_r2s: Dict[str, float] = {}
    loo_preds_map: Dict[str, torch.Tensor] = {}
    sub_valid_map: Dict[str, torch.Tensor] = {}
    subj_means_map: Dict[str, torch.Tensor] = {}

    for mod in mods:
        valid_key = f"{mod}_valid"
        dim = max((int(subs[i][mod].size(1)) for i in tr_idx if mod in subs[i]), default=0)

        per_sub_valid: List[Optional[torch.Tensor]] = []
        for i in tr_idx:
            if mod not in subs[i] or subs[i][mod].size(0) == 0:
                per_sub_valid.append(None)
                continue
            x = subs[i][mod]
            v_mask = subs[i].get(valid_key, torch.ones(x.size(0), dtype=torch.bool))[:x.size(0)].bool()
            per_sub_valid.append(x[v_mask] if v_mask.any() else None)

        valid_chunks = [c for c in per_sub_valid if c is not None and c.size(0) > 0]
        if not valid_chunks or dim == 0:
            mu = torch.zeros(1, dim, dtype=torch.float32)
            sd = torch.zeros(1, dim, dtype=torch.float32)
            if dim > 0:
                k_lat = min(int(d_lat), dim)
                init_basis = torch.zeros(int(d_lat), dim, dtype=torch.float32)
                init_basis[:k_lat, :k_lat] = torch.eye(k_lat, dtype=torch.float32)
            else:
                init_basis = torch.empty(0, 0, dtype=torch.float32)
            stats[mod] = {
                "mu": mu,
                "sd": sd,
                "out_dim": dim,
                "init_basis": init_basis,
                "w_ridge_anchor": torch.zeros(dim, dtype=torch.float32),
            }
            loo_r2s[mod] = 0.0
            loo_preds_map[mod] = torch.zeros(n_tr, dtype=torch.float64)
            sub_valid_map[mod] = torch.zeros(n_tr, dtype=torch.bool)
            subj_means_map[mod] = torch.zeros(n_tr, dim, dtype=torch.float64)
            continue

        all_tr = torch.cat(valid_chunks, dim=0).float()
        mu = torch.nan_to_num(all_tr.mean(dim=0, keepdim=True), nan=0.0, posinf=0.0, neginf=0.0)
        if all_tr.size(0) > 1:
            sd = torch.nan_to_num(all_tr.std(dim=0, keepdim=True, unbiased=False), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            sd = torch.zeros(1, dim, dtype=torch.float32)

        subj_means = torch.zeros(n_tr, dim, dtype=torch.float64)
        sub_valid = torch.zeros(n_tr, dtype=torch.bool)
        for pos, c in enumerate(per_sub_valid):
            if c is None or c.size(0) == 0:
                continue
            z_c = _safe_zscore(c.float(), mu, sd, clip_z)
            subj_means[pos] = z_c.double().mean(dim=0)
            sub_valid[pos] = True

        k_lat = min(int(d_lat), dim)
        n_v = int(sub_valid.sum().item())
        if n_v >= 4:
            X_sub = subj_means[sub_valid]
            X_sub_mean = X_sub.mean(dim=0, keepdim=True)
            X_sub_c = X_sub - X_sub_mean
            Vt_sub, inv_sqrt_sub, inv_sqrt_perp, _ = _compute_subject_oas_components(X_sub_c)

            r_eff = int(Vt_sub.size(0))
            k_take = min(k_lat, r_eff)
            basis_top = Vt_sub[:k_take].contiguous().float()
            if k_take < int(d_lat):
                pad_rows = torch.zeros(int(d_lat) - k_take, dim, dtype=torch.float32)
                init_basis = torch.cat([basis_top, pad_rows], dim=0)
            else:
                init_basis = basis_top
            init_basis = torch.nan_to_num(init_basis, nan=0.0, posinf=0.0, neginf=0.0)

            loo_iso = _compute_analytic_loocv_on_matrix(subj_means, sub_valid, y_norm_tr)
            diff_scale = inv_sqrt_sub - inv_sqrt_perp
            proj_sub = X_sub_c @ Vt_sub.T
            X_sub_oas = inv_sqrt_perp * X_sub_c + (proj_sub * diff_scale.unsqueeze(0)) @ Vt_sub
            subj_means_oas = torch.zeros_like(subj_means)
            subj_means_oas[sub_valid] = torch.nan_to_num(X_sub_oas, nan=0.0, posinf=0.0, neginf=0.0)
            loo_oas = _compute_analytic_loocv_on_matrix(subj_means_oas, sub_valid, y_norm_tr)

            if float(loo_oas["loo_r2"]) > max(float(loo_iso["loo_r2"]), r2_floor) + 1e-4:
                loo_res = dict(loo_oas)
                w_oas = loo_oas["w_ridge_anchor"].to(dtype=torch.float64)
                w_orig = inv_sqrt_perp * w_oas + Vt_sub.T @ ((Vt_sub @ w_oas) * diff_scale)
                loo_res["w_ridge_anchor"] = torch.nan_to_num(w_orig.float(), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                loo_res = dict(loo_iso)
        else:
            Z_all = _safe_zscore(all_tr, mu, sd, clip_z).to(dtype=torch.float64)
            n_turns = max(int(Z_all.size(0)), 1)
            C = (Z_all.T @ Z_all) / float(n_turns)
            C = 0.5 * (C + C.T)
            C = torch.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
            _, evecs = torch.linalg.eigh(C)
            basis_top = evecs[:, -k_lat:].flip(dims=[1]).T.contiguous().float()
            if k_lat < int(d_lat):
                pad_rows = torch.zeros(int(d_lat) - k_lat, dim, dtype=torch.float32)
                init_basis = torch.cat([basis_top, pad_rows], dim=0)
            else:
                init_basis = basis_top
            init_basis = torch.nan_to_num(init_basis, nan=0.0, posinf=0.0, neginf=0.0)
            loo_res = _compute_analytic_loocv_on_matrix(subj_means, sub_valid, y_norm_tr)

        if float(loo_res["loo_r2"]) > r2_floor:
            w_ridge_anchor = torch.nan_to_num(
                loo_res["w_ridge_anchor"].float(), nan=0.0, posinf=0.0, neginf=0.0
            )
        else:
            w_ridge_anchor = torch.zeros(dim, dtype=torch.float32)

        loo_r2s[mod] = float(loo_res["loo_r2"])
        loo_preds_map[mod] = loo_res["loo_preds_norm"]
        sub_valid_map[mod] = sub_valid
        subj_means_map[mod] = subj_means

        stats[mod] = {
            "mu": mu,
            "sd": sd,
            "out_dim": dim,
            "init_basis": init_basis,
            "w_ridge_anchor": w_ridge_anchor,
        }

    stats["target"] = {"mean": y_mean, "std": y_std}

    _augment_adaptive_rkhs(
        stats=stats,
        subj_means_map=subj_means_map,
        sub_valid_map=sub_valid_map,
        loo_r2s=loo_r2s,
        loo_preds_map=loo_preds_map,
        y_norm_tr=y_norm_tr,
        mods=mods,
        r2_floor=r2_floor,
        allow_rbf=allow_rbf,
        allow_tp=allow_tp,
    )

    r2_ceil = max(1.0 - r2_floor, r2_floor + 1e-4)
    tau0: Dict[str, float] = {}
    for m in mods:
        r2_raw = float(loo_r2s.get(m, 0.0))
        if not math.isfinite(r2_raw):
            r2_raw = r2_floor
        r2_tilde = min(max(r2_raw, r2_floor), r2_ceil)
        tau0[m] = r2_tilde / (1.0 - r2_tilde)

    tau0_sum = sum(tau0.values())
    if len(mods) > 0 and tau0_sum > 0.0:
        oos_prior = {m: float(tau0[m] / tau0_sum) for m in mods}
    else:
        uni = 1.0 / float(max(len(mods), 1))
        oos_prior = {m: uni for m in mods}

    M = len(mods)
    if M == 0:
        R_lw = torch.zeros((0, 0), dtype=torch.float64)
    else:
        I_M = torch.eye(M, dtype=torch.float64)
        if n_tr >= 4 and M >= 2:
            if pairwise_err_corr:
                eta_map: Dict[str, torch.Tensor] = {}
                eta_ok: Dict[str, bool] = {}
                for m in mods:
                    v_m = sub_valid_map[m]
                    n_v = int(v_m.sum().item())
                    eta_full = torch.zeros(n_tr, dtype=torch.float64)
                    ok_m = False
                    if n_v >= 4:
                        p_m = loo_preds_map[m][v_m].to(dtype=torch.float64)
                        y_m = y_norm_tr[v_m].to(dtype=torch.float64)
                        p_c = p_m - p_m.mean()
                        y_c = y_m - y_m.mean()
                        beta_m = (p_c * y_c).sum() / y_c.pow(2).sum().clamp(min=1e-12)
                        eta_m = p_c - beta_m * y_c
                        eta_m = torch.nan_to_num(eta_m, nan=0.0, posinf=0.0, neginf=0.0)
                        eta_full[v_m] = eta_m
                        ok_m = True
                    eta_map[m] = eta_full
                    eta_ok[m] = ok_m

                R_hat = I_M.clone()
                phi_off_sum = 0.0
                gamma_off_sum = 0.0
                for i in range(M):
                    mi = mods[i]
                    if not eta_ok[mi]:
                        continue
                    for j in range(i + 1, M):
                        mj = mods[j]
                        if not eta_ok[mj]:
                            continue
                        m_ij = sub_valid_map[mi] & sub_valid_map[mj]
                        n_ij = int(m_ij.sum().item())
                        if n_ij >= 4:
                            ei = eta_map[mi][m_ij]
                            ej = eta_map[mj][m_ij]
                            ei_c = ei - ei.mean()
                            ej_c = ej - ej.mean()
                            si = ei_c.std(unbiased=False)
                            sj = ej_c.std(unbiased=False)
                            if (
                                torch.isfinite(si)
                                and torch.isfinite(sj)
                                and float(si.item()) >= 1e-10
                                and float(sj.item()) >= 1e-10
                            ):
                                zi = ei_c / si
                                zj = ej_c / sj
                                prod_ij = zi * zj
                                r_ij = float(prod_ij.mean().item())
                                if math.isfinite(r_ij):
                                    r_ij = min(max(r_ij, -1.0), 1.0)
                                    phi_ij = float(((prod_ij - r_ij).pow(2).sum() / float(n_ij * n_ij)).item())
                                    if not math.isfinite(phi_ij):
                                        phi_ij = 0.0
                                    R_hat[i, j] = r_ij
                                    R_hat[j, i] = r_ij
                                    phi_off_sum += phi_ij
                                    gamma_off_sum += r_ij * r_ij
                R_hat = torch.nan_to_num(R_hat, nan=0.0, posinf=0.0, neginf=0.0)
                R_hat = 0.5 * (R_hat + R_hat.T)
                R_hat.fill_diagonal_(1.0)
                phi = 2.0 * phi_off_sum
                gamma = 2.0 * gamma_off_sum
                delta_lw = min(max(phi / max(gamma, 1e-12), 0.0), 1.0)
                R_lw = (1.0 - delta_lw) * R_hat + delta_lw * I_M
            else:
                Z = torch.zeros((n_tr, M), dtype=torch.float64)
                for idx, m in enumerate(mods):
                    v_m = sub_valid_map[m]
                    n_v = int(v_m.sum().item())
                    if n_v >= 4:
                        p_m = loo_preds_map[m][v_m].to(dtype=torch.float64)
                        y_m = y_norm_tr[v_m].to(dtype=torch.float64)
                        p_c = p_m - p_m.mean()
                        y_c = y_m - y_m.mean()
                        beta_m = (p_c * y_c).sum() / y_c.pow(2).sum().clamp(min=1e-12)
                        eta_m = p_c - beta_m * y_c
                        eta_mean = eta_m.mean()
                        eta_std = eta_m.std(unbiased=False)
                        if torch.isfinite(eta_std) and float(eta_std.item()) >= 1e-10:
                            Z[v_m, idx] = (eta_m - eta_mean) / eta_std

                Z = torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
                R_hat = (Z.T @ Z) / float(max(n_tr, 1))
                R_hat = torch.nan_to_num(R_hat, nan=0.0, posinf=0.0, neginf=0.0)
                R_hat = 0.5 * (R_hat + R_hat.T)
                R_hat.fill_diagonal_(1.0)

                outer = Z.unsqueeze(2) * Z.unsqueeze(1)
                phi = float(((outer - R_hat.unsqueeze(0)).pow(2).sum(dim=(1, 2)).mean() / float(n_tr)).item())
                gamma = float((R_hat - I_M).pow(2).sum().item())
                delta_lw = min(max(phi / max(gamma, 1e-12), 0.0), 1.0)
                R_lw = (1.0 - delta_lw) * R_hat + delta_lw * I_M
        else:
            R_lw = I_M.clone()

        R_lw = torch.nan_to_num(R_lw, nan=0.0, posinf=0.0, neginf=0.0)
        R_lw = 0.5 * (R_lw + R_lw.T)
        R_lw.fill_diagonal_(1.0)
        lam_min = float(torch.linalg.eigvalsh(R_lw).min().item())
        if lam_min < 1e-3:
            alpha = (1e-3 - lam_min) / max(1.0 - lam_min, 1e-12)
            alpha = min(max(alpha, 0.0), 1.0)
            R_lw = (1.0 - alpha) * R_lw + alpha * I_M
            R_lw = 0.5 * (R_lw + R_lw.T)
            R_lw.fill_diagonal_(1.0)

    stats["tau0_prior"] = {m: float(tau0[m]) for m in mods}
    stats["oos_prior"] = oos_prior
    stats["err_corr"] = R_lw.float()
    return stats


def _standardize_valid(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    stat_dict: Union[dict, Tuple[torch.Tensor, torch.Tensor]],
    clip_z: float,
) -> torch.Tensor:

    if isinstance(stat_dict, dict):
        mu = stat_dict["mu"]
        sd = stat_dict["sd"]
    else:
        mu, sd = stat_dict

    x_f = x.float()
    mu = mu.to(device=x_f.device, dtype=x_f.dtype)
    sd = sd.to(device=x_f.device, dtype=x_f.dtype)
    z = _safe_zscore(x_f, mu, sd, clip_z)
    return z * valid_mask.unsqueeze(-1).to(z.dtype)


class DVlogTurnDataset(Dataset):


    def __init__(
        self,
        subs: List[dict],
        indices: List[int],
        stats: Optional[Dict[str, Union[dict, Tuple[torch.Tensor, torch.Tensor]]]] = None,
        clip_z: float = 5.0,
        mods: Tuple[str, ...] = ("audio", "visual"),
    ):
        self.records = [subs[i] for i in indices]
        self.stats = stats
        self.clip_z = float(clip_z)
        self.mods = tuple(mods)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        k = min(rec[m].size(0) for m in self.mods)
        item = {
            "pid": rec["pid"],
            "y": float(rec["y"]),
            "sample_idx": int(idx),
        }
        for mod in self.mods:
            vm = rec.get(f"{mod}_valid", torch.ones(k, dtype=torch.bool))[:k].bool()
            x = rec[mod][:k]
            if self.stats is not None:
                x = _standardize_valid(x, vm, self.stats[mod], self.clip_z)
            else:
                x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0) * vm.unsqueeze(-1).float()
            item[mod] = x
            item[f"{mod}_valid"] = vm
        return item


EDaicTurnDataset = DVlogTurnDataset


def collate_turn_batch(
    batch: List[dict],
    mods: Optional[Tuple[str, ...]] = None,
) -> dict:

    if not batch:
        resolved_mods = tuple(mods) if mods is not None else ()
        out = {
            "mask": torch.zeros(0, 0, dtype=torch.bool),
            "turn_mask": torch.zeros(0, 0, dtype=torch.bool),
            "y": torch.zeros(0, dtype=torch.float32),
            "sample_idx": torch.zeros(0, dtype=torch.long),
        }
        for m in resolved_mods:
            out[m] = torch.zeros(0, 0, 0, dtype=torch.float32)
            out[f"{m}_valid"] = torch.zeros(0, 0, dtype=torch.bool)
        return out

    if mods is None:
        canonical = ("text", "audio", "visual")
        tensor_keys = [
            k
            for k, v in batch[0].items()
            if not k.endswith("_valid")
            and k not in ("pid", "y", "sample_idx", "mask", "turn_mask", "split", "mods")
            and isinstance(v, torch.Tensor)
            and v.dim() == 2
        ]
        ordered = [m for m in canonical if m in tensor_keys]
        extras = [m for m in tensor_keys if m not in canonical]
        resolved_mods = tuple(ordered + extras)
    else:
        resolved_mods = tuple(mods)

    B = len(batch)
    K_max = max(min(item[m].size(0) for m in resolved_mods) for item in batch)

    mod_tensors: Dict[str, torch.Tensor] = {}
    mod_valids: Dict[str, torch.Tensor] = {}
    for m in resolved_mods:
        dm = int(batch[0][m].size(1))
        mod_tensors[m] = torch.zeros(B, K_max, dm, dtype=torch.float32)
        mod_valids[m] = torch.zeros(B, K_max, dtype=torch.bool)

    turn_mask = torch.zeros(B, K_max, dtype=torch.bool)
    y = torch.zeros(B, dtype=torch.float32)
    sample_idx = torch.zeros(B, dtype=torch.long)

    for b, item in enumerate(batch):
        k = min(item[m].size(0) for m in resolved_mods)
        for m in resolved_mods:
            vm = item.get(f"{m}_valid", torch.ones(k, dtype=torch.bool))[:k].bool()
            x = torch.nan_to_num(item[m][:k], nan=0.0, posinf=0.0, neginf=0.0) * vm.unsqueeze(-1).to(item[m].dtype)
            mod_tensors[m][b, :k] = x
            mod_valids[m][b, :k] = vm
        turn_mask[b, :k] = True
        y[b] = item["y"]
        sample_idx[b] = int(item.get("sample_idx", b))

    out = {
        "mask": turn_mask,
        "turn_mask": turn_mask,
        "y": y,
        "sample_idx": sample_idx,
    }
    for m in resolved_mods:
        out[m] = mod_tensors[m]
        out[f"{m}_valid"] = mod_valids[m]
    return out


def build_dataloader(
    subs: List[dict],
    indices: List[int],
    stats: Optional[Dict[str, Union[dict, Tuple[torch.Tensor, torch.Tensor]]]] = None,
    clip_z: float = 5.0,
    batch_size: Optional[int] = 4,
    shuffle: bool = False,
    drop_last: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    mods: Tuple[str, ...] = ("audio", "visual"),
) -> DataLoader:
    mods_tuple = tuple(mods)
    ds = DVlogTurnDataset(subs, indices, stats=stats, clip_z=clip_z, mods=mods_tuple)
    bs = max(1, len(ds)) if batch_size is None else max(1, int(batch_size))
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=functools.partial(collate_turn_batch, mods=mods_tuple),
    )
