import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

BASELINE_NAMES: Tuple[str, ...] = (
    "ridge",
    "concat_mlp",
    "late_softmax",
    "mult_attn",
    "deep_ensemble",
    "mc_dropout",
)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _norm_cdf(z: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(z * _INV_SQRT2))


def masked_softmax(logits: torch.Tensor, valid_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    orig_dtype = logits.dtype
    z = logits.float()
    mask = valid_mask.bool()
    has_valid = mask.any(dim=dim, keepdim=True)
    z_for_max = z.masked_fill(~mask, -1e30)
    z_max = torch.where(
        has_valid,
        z_for_max.max(dim=dim, keepdim=True).values,
        torch.zeros_like(has_valid, dtype=z.dtype),
    )
    z_shift = torch.where(mask, z - z_max, torch.zeros_like(z))
    exp_z = torch.exp(z_shift) * mask.float()
    denom = exp_z.sum(dim=dim, keepdim=True).clamp(min=1e-12)
    probs = (exp_z / denom) * has_valid.float()
    return probs.to(orig_dtype)


def _interp_quantile(cdf: torch.Tensor, y_grid: torch.Tensor, alpha: float) -> torch.Tensor:
    B_sz = cdf.size(0)
    if B_sz == 0:
        return torch.zeros(0, device=cdf.device, dtype=cdf.dtype)
    ge = cdf >= alpha
    ge_safe = ge.clone()
    ge_safe[:, -1] = True
    idx = ge_safe.float().argmax(dim=-1)
    idx_prev = (idx - 1).clamp(min=0)

    cdf_hi = cdf.gather(1, idx.unsqueeze(-1)).squeeze(-1)
    cdf_lo = torch.where(
        idx > 0,
        cdf.gather(1, idx_prev.unsqueeze(-1)).squeeze(-1),
        torch.zeros(B_sz, device=cdf.device, dtype=cdf.dtype),
    )
    y_hi = y_grid[idx]
    y_lo = torch.where(idx > 0, y_grid[idx_prev], y_grid[:1].expand(B_sz))
    denom = (cdf_hi - cdf_lo).clamp(min=1e-12)
    frac = ((alpha - cdf_lo) / denom).clamp(min=0.0, max=1.0)
    return y_lo + frac * (y_hi - y_lo)


def _resolve_eff_masks(
    batch: dict,
    modalities: Tuple[str, ...],
    active_mods: Optional[Tuple[str, ...]],
    eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[List[str], Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
    turn_mask = (batch["turn_mask"] if "turn_mask" in batch else batch["mask"]).bool()
    if active_mods is None:
        eff_mods = [m for m in modalities if m in batch]
    else:
        eff_mods = [m for m in active_mods if m in modalities]
    if not eff_mods:
        raise ValueError(f"No valid active modalities found in {active_mods or modalities}.")

    mm_tensor: Optional[torch.Tensor] = None
    if eval_mod_mask is not None and isinstance(eval_mod_mask, torch.Tensor):
        mm_tensor = eval_mod_mask.to(device=turn_mask.device).bool()
        if mm_tensor.dim() not in (2, 3):
            raise ValueError(f"eval_mod_mask Tensor must be 2D or 3D, got {tuple(mm_tensor.shape)}")
    elif eval_mod_mask is not None and not isinstance(eval_mod_mask, dict):
        raise TypeError(f"Unsupported eval_mod_mask type: {type(eval_mod_mask).__name__}")

    clean_x: Dict[str, torch.Tensor] = {}
    eff_masks: Dict[str, torch.Tensor] = {}
    for idx_m, m in enumerate(eff_mods):
        mod_valid = batch.get(f"{m}_valid", None)
        eff_m = (turn_mask & mod_valid.bool()) if mod_valid is not None else turn_mask.clone()
        if mm_tensor is not None:
            if mm_tensor.dim() == 2:
                eff_m = eff_m & mm_tensor[:, idx_m].unsqueeze(1)
            else:
                eff_m = eff_m & mm_tensor[:, :, idx_m]
        elif isinstance(eval_mod_mask, dict) and (m in eval_mod_mask) and (eval_mod_mask[m] is not None):
            mm_m = eval_mod_mask[m].to(device=turn_mask.device).bool()
            if mm_m.dim() == 1:
                eff_m = eff_m & mm_m.unsqueeze(1)
            elif mm_m.dim() == 2:
                eff_m = eff_m & mm_m
            else:
                raise ValueError(f"eval_mod_mask[{m!r}] must be 1D or 2D, got {tuple(mm_m.shape)}")

        x_raw = batch[m].float()
        x_safe = torch.where(eff_m.unsqueeze(-1), torch.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(x_raw))
        clean_x[m] = x_safe
        eff_masks[m] = eff_m

    return eff_mods, clean_x, eff_masks, turn_mask


def _pool_subject_means(
    modalities: Tuple[str, ...],
    dims: Dict[str, int],
    eff_mods: List[str],
    clean_x: Dict[str, torch.Tensor],
    eff_masks: Dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:

    B = next(iter(clean_x.values())).size(0)
    pooled: Dict[str, torch.Tensor] = {}
    avail_list: List[torch.Tensor] = []
    for m in modalities:
        if m in clean_x:
            xm = clean_x[m]
            em = eff_masks[m]
            hv = em.any(dim=1)
            cnt = em.sum(dim=1, keepdim=True).to(dtype).clamp(min=1.0)
            mean_m = (xm * em.unsqueeze(-1).to(dtype)).sum(dim=1) / cnt
            mean_m = mean_m * hv.unsqueeze(-1).to(dtype)
            pooled[m] = mean_m
            if m in eff_mods:
                avail_list.append(hv)
        else:
            pooled[m] = torch.zeros(B, dims[m], device=device, dtype=dtype)
    avail_sub = torch.stack(avail_list, dim=-1) if avail_list else torch.zeros(B, 0, device=device, dtype=torch.bool)
    return pooled, avail_sub


class _BaselineMixin(nn.Module):


    def _init_head_buffers(
        self,
        modalities: Tuple[str, ...],
        dims: Dict[str, int],
        task_type: str,
        y_min: float,
        y_max: float,
        num_thresholds: Optional[int],
    ) -> None:
        self.modalities = tuple(modalities)
        self.dims = {m: int(dims[m]) for m in self.modalities}
        self.task_type = str(task_type).strip().lower()
        self.y_min = 0.0 if self.task_type == "binary" else float(y_min)
        self.y_max = 1.0 if self.task_type == "binary" else float(y_max)
        if self.task_type == "binary":
            self.num_thresholds = 1 if num_thresholds is None else int(num_thresholds)
        else:
            self.num_thresholds = 24 if num_thresholds is None else int(num_thresholds)
        self.delta_tau = (self.y_max - self.y_min) / float(max(self.num_thresholds, 1))

        taus = torch.tensor(
            [self.y_min + (k + 0.5) * self.delta_tau for k in range(self.num_thresholds)],
            dtype=torch.float32,
        )
        y_grid = torch.tensor(
            [self.y_min + k * self.delta_tau for k in range(self.num_thresholds + 1)],
            dtype=torch.float32,
        )
        self.register_buffer("taus", taus)
        self.register_buffer("y_grid", y_grid)
        self.register_buffer("y_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(1.0, dtype=torch.float32))

    @torch.no_grad()
    def set_target_stats(self, mean: float, std: float) -> None:
        self.y_mean.fill_(float(mean))
        self.y_std.fill_(max(float(std), 1e-5))

    def get_delta_tau_tilde(self) -> torch.Tensor:
        return (self.y_max - self.y_min) / (float(max(self.num_thresholds, 1)) * self.y_std.clamp(min=1e-5))

    def _build_gaussian_aux(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        w_sub: torch.Tensor,
        var_alea: Optional[torch.Tensor] = None,
        var_disagree: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        taus = self.taus.to(device=mu.device, dtype=mu.dtype)
        y_grid = self.y_grid.to(device=mu.device, dtype=mu.dtype)
        sig = sigma.clamp(min=1e-4)

        probs = _norm_cdf((mu.unsqueeze(-1) - taus.unsqueeze(0)) / sig.unsqueeze(-1))
        probs = probs.clamp(1e-6, 1.0 - 1e-6)
        logits = torch.logit(probs)

        q_0 = (1.0 - probs[:, :1]).clamp(min=0.0)
        q_mid = (probs[:, :-1] - probs[:, 1:]).clamp(min=0.0)
        q_K = probs[:, -1:].clamp(min=0.0)
        q_raw = torch.cat([q_0, q_mid, q_K], dim=-1)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = torch.cumsum(q, dim=-1)

        q05 = _interp_quantile(cdf, y_grid, 0.05).clamp(min=self.y_min, max=self.y_max)
        q95 = _interp_quantile(cdf, y_grid, 0.95).clamp(min=self.y_min, max=self.y_max)
        pred_out = mu.clamp(min=self.y_min, max=self.y_max)
        q05 = torch.minimum(q05, pred_out)
        q95 = torch.maximum(q95, pred_out)

        va = sig.pow(2) if var_alea is None else var_alea
        vd = torch.zeros_like(sig) if var_disagree is None else var_disagree
        sigma_total = sig / self.y_std.to(device=sig.device, dtype=sig.dtype).clamp(min=1e-5)

        aux = {
            "pred": pred_out,
            "raw_mu": mu,
            "raw_sigma": sig,
            "probs": probs,
            "logits": logits,
            "y_std_pred": sig,
            "sigma_total": sigma_total,
            "var_alea": va,
            "var_epi": vd,
            "var_disagree": vd,
            "q05": q05,
            "q95": q95,
            "w_sub": w_sub,
            "w_sub_lat": w_sub,
            "syn_ratio": torch.zeros_like(pred_out),
            "delta_syn_abs": torch.zeros_like(pred_out),
        }
        return pred_out, aux

    def _build_binary_aux(
        self,
        logit: torch.Tensor,
        w_sub: torch.Tensor,
        sigma_total_override: Optional[torch.Tensor] = None,
        var_alea: Optional[torch.Tensor] = None,
        var_disagree: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        logit_1d = logit.view(-1)
        p1 = torch.sigmoid(logit_1d)
        probs = p1.unsqueeze(-1)
        logits = logit_1d.unsqueeze(-1)
        if sigma_total_override is None:
            sig = 2.0 * torch.sqrt((p1 * (1.0 - p1)).clamp(min=1e-6))
        else:
            sig = sigma_total_override
        va = (p1 * (1.0 - p1)) if var_alea is None else var_alea
        vd = torch.zeros_like(p1) if var_disagree is None else var_disagree
        aux = {
            "pred": p1,
            "raw_mu": logit_1d,
            "raw_sigma": sig,
            "probs": probs,
            "logits": logits,
            "y_std_pred": sig,
            "sigma_total": sig,
            "var_alea": va,
            "var_epi": vd,
            "var_disagree": vd,
            "q05": p1,
            "q95": p1,
            "w_sub": w_sub,
            "w_sub_lat": w_sub,
            "syn_ratio": torch.zeros_like(p1),
            "delta_syn_abs": torch.zeros_like(p1),
        }
        return p1, aux


class MultimodalRidgeBaseline(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        feat_dropout: float = 0.0,
    ):
        super().__init__()
        _ = feat_dropout
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        tot_dim = sum(self.dims[m] for m in self.modalities)
        self.tot_dim = int(tot_dim)
        self.register_buffer("w_ridge", torch.zeros(self.tot_dim, dtype=torch.float32))
        self.register_buffer("b_ridge", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("sigma_loocv", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("platt_a", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("platt_b", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("best_lambda", torch.tensor(1.0, dtype=torch.float32))

    @torch.no_grad()
    def fit_from_loader(self, loader) -> Dict[str, float]:
        xs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        dev = self.w_ridge.device
        for batch in loader:
            eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, self.modalities, None)
            pooled, _ = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, torch.device("cpu"), torch.float32)
            x_cat = torch.cat([pooled[m] for m in self.modalities], dim=-1)
            xs.append(x_cat)
            ys.append(batch["y"].float().view(-1))

        X = torch.cat(xs, dim=0).double()
        y = torch.cat(ys, dim=0).double()
        n = int(X.size(0))
        if n < 3 or self.tot_dim == 0:
            self.w_ridge.zero_()
            self.b_ridge.fill_(float(y.mean().item()) if n > 0 else 0.0)
            self.sigma_loocv.fill_(max(float(y.std(unbiased=False).item()) if n > 1 else 1.0, 0.1))
            return {"best_lambda": 1e6, "sigma_loocv": float(self.sigma_loocv.item())}

        X_bar = X.mean(dim=0, keepdim=True)
        X_c = X - X_bar
        y_bar = y.mean()
        y_c = y - y_bar

        U, s, Vt = torch.linalg.svd(X_c, full_matrices=False)
        s2 = s.pow(2)
        lambdas = torch.logspace(-2.0, 6.0, steps=60, dtype=torch.float64)
        d = s2.unsqueeze(0) / (s2.unsqueeze(0) + lambdas.unsqueeze(1))
        Ut_y = U.T @ y_c
        y_hat = y_bar + (d * Ut_y.unsqueeze(0)) @ U.T
        H_diag = ((1.0 / float(n)) + (d @ (U.pow(2).T))).clamp(max=1.0 - 1e-6)
        e_loo = (y.unsqueeze(0) - y_hat) / (1.0 - H_diag)
        y_loo = y.unsqueeze(0) - e_loo
        mse_loo = e_loo.pow(2).mean(dim=1)

        best_g = int(torch.argmin(mse_loo).item())
        lam_star = float(lambdas[best_g].item())
        w_star = Vt.T @ ((s / (s2 + lam_star)) * Ut_y)
        b_star = y_bar - (X_bar.squeeze(0) * w_star).sum()
        y_loo_best = y_loo[best_g]

        self.w_ridge.copy_(torch.nan_to_num(w_star, nan=0.0, posinf=0.0, neginf=0.0).to(device=dev, dtype=torch.float32))
        self.b_ridge.fill_(float(b_star.item()))
        self.best_lambda.fill_(lam_star)

        if self.task_type == "binary":

            z_loo = y_loo_best.detach().float()
            y_bin = (y >= 0.5).float()
            a = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            c = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            opt = torch.optim.LBFGS([a, c], lr=0.5, max_iter=60)

            def _closure():
                opt.zero_grad()
                logits = a * z_loo + c
                loss = F.binary_cross_entropy_with_logits(logits, y_bin) + 1e-4 * (a.pow(2) + c.pow(2))
                loss.backward()
                return loss

            with torch.enable_grad():
                opt.step(_closure)
            self.platt_a.fill_(float(a.detach().item()))
            self.platt_b.fill_(float(c.detach().item()))
            self.sigma_loocv.fill_(1.0)
            return {"best_lambda": lam_star, "platt_a": float(self.platt_a.item()), "platt_b": float(self.platt_b.item())}

        sig_loo = float(torch.sqrt(mse_loo[best_g].clamp(min=1e-4)).item())
        sig_loo = max(sig_loo, 0.1)
        self.sigma_loocv.fill_(sig_loo)
        return {"best_lambda": lam_star, "sigma_loocv": sig_loo}

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = self.w_ridge.device
        dtype = self.w_ridge.dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)
        x_cat = torch.cat([pooled[m] for m in self.modalities], dim=-1)
        raw_out = (x_cat * self.w_ridge.unsqueeze(0)).sum(dim=-1) + self.b_ridge

        w_sub = avail_sub.to(dtype)
        w_sub = w_sub / w_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)

        if self.task_type == "binary":
            logit = self.platt_a * raw_out + self.platt_b
            ones = torch.ones_like(logit)
            return self._build_binary_aux(logit, w_sub, sigma_total_override=ones, var_alea=ones, var_disagree=torch.zeros_like(logit))

        sigma = self.sigma_loocv.expand_as(raw_out)
        return self._build_gaussian_aux(raw_out, sigma, w_sub)


class ConcatMLPBaseline(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        feat_dropout: float = 0.45,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        tot_dim = sum(self.dims[m] for m in self.modalities)
        self.hidden_dim = int(hidden_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(tot_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(feat_dropout)),
        )
        self.res_block = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(feat_dropout)),
        )
        out_dim = 1 if self.task_type == "binary" else 2
        self.head = nn.Linear(self.hidden_dim, out_dim)

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = self.head.weight.device
        dtype = self.head.weight.dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)
        x_cat = torch.cat([pooled[m] for m in self.modalities], dim=-1)

        h = self.in_proj(x_cat)
        h = h + self.res_block(h)
        out = self.head(h)

        w_sub = avail_sub.to(dtype)
        w_sub = w_sub / w_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)

        if self.task_type == "binary":
            return self._build_binary_aux(out.squeeze(-1), w_sub)

        mu = out[:, 0]
        sigma = F.softplus(out[:, 1]) + 0.1
        return self._build_gaussian_aux(mu, sigma, w_sub)


class LateSoftmaxBaseline(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        feat_dropout: float = 0.45,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.hidden_dim = int(hidden_dim)
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(self.dims[m], self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
                nn.Dropout(float(feat_dropout)),
            )
            for m in self.modalities
        })
        out_dim = 1 if self.task_type == "binary" else 2
        self.uni_heads = nn.ModuleDict({m: nn.Linear(self.hidden_dim, out_dim) for m in self.modalities})
        self.gate_heads = nn.ModuleDict({m: nn.Linear(self.hidden_dim, 1) for m in self.modalities})

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)

        preds_m: List[torch.Tensor] = []
        sigmas_m: List[torch.Tensor] = []
        gates_m: List[torch.Tensor] = []
        for idx, m in enumerate(eff_mods):
            hm = self.encoders[m](pooled[m])
            um = self.uni_heads[m](hm)
            gm = self.gate_heads[m](hm).squeeze(-1)
            preds_m.append(um[:, 0])
            if self.task_type != "binary":
                sigmas_m.append(F.softplus(um[:, 1]) + 0.1)
            gates_m.append(gm)

        gate_stack = torch.stack(gates_m, dim=-1)
        w_sub = masked_softmax(gate_stack, avail_sub, dim=-1)
        pred_stack = torch.stack(preds_m, dim=-1)
        fused_pred = (w_sub * pred_stack).sum(dim=-1)

        if self.task_type == "binary":
            return self._build_binary_aux(fused_pred, w_sub)

        sig_stack = torch.stack(sigmas_m, dim=-1)
        var_alea = (w_sub * sig_stack.pow(2)).sum(dim=-1)
        var_disagree = (w_sub * (pred_stack - fused_pred.unsqueeze(-1)).pow(2)).sum(dim=-1)
        sigma = torch.sqrt((var_alea + var_disagree).clamp(min=1e-4))
        return self._build_gaussian_aux(fused_pred, sigma, w_sub, var_alea=var_alea, var_disagree=var_disagree)


class MultAttnBaseline(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        feat_dropout: float = 0.45,
        d_model: int = 32,
        nhead: int = 2,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.d_model = int(d_model)
        self.mod_projs = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(self.dims[m], self.d_model),
                nn.LayerNorm(self.d_model),
                nn.GELU(),
                nn.Dropout(float(feat_dropout)),
            )
            for m in self.modalities
        })
        self.mod_type_emb = nn.Parameter(torch.zeros(len(self.modalities), self.d_model))
        nn.init.normal_(self.mod_type_emb, std=0.02)

        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=self.d_model * 2,
            dropout=float(feat_dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        out_dim = 1 if self.task_type == "binary" else 2
        self.head = nn.Linear(self.d_model, out_dim)

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        tok_list: List[torch.Tensor] = []
        mask_list: List[torch.Tensor] = []
        avail_list: List[torch.Tensor] = []

        for m in eff_mods:
            m_idx = self.modalities.index(m)
            em = eff_masks[m]
            hm = self.mod_projs[m](clean_x[m]) + self.mod_type_emb[m_idx].view(1, 1, -1)
            hm = hm * em.unsqueeze(-1).to(hm.dtype)
            tok_list.append(hm)
            mask_list.append(em)
            avail_list.append(em.any(dim=1))

        tokens = torch.cat(tok_list, dim=1)
        valid_tok = torch.cat(mask_list, dim=1)
        any_valid = valid_tok.any(dim=1)


        safe_pad_mask = ~valid_tok
        if (~any_valid).any():
            safe_pad_mask = safe_pad_mask.clone()
            safe_pad_mask[~any_valid, 0] = False

        enc = self.attn_layer(tokens, src_key_padding_mask=safe_pad_mask)
        enc = torch.nan_to_num(enc, nan=0.0, posinf=0.0, neginf=0.0)
        vf = valid_tok.unsqueeze(-1).to(enc.dtype)
        denom = vf.sum(dim=1).clamp(min=1.0)
        pooled = self.out_norm((enc * vf).sum(dim=1) / denom) * any_valid.unsqueeze(-1).to(enc.dtype)

        out = self.head(pooled)
        dtype = out.dtype
        avail_sub = torch.stack(avail_list, dim=-1).to(dtype)
        w_sub = avail_sub / avail_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)

        if self.task_type == "binary":
            return self._build_binary_aux(out.squeeze(-1), w_sub)

        mu = out[:, 0]
        sigma = F.softplus(out[:, 1]) + 0.1
        return self._build_gaussian_aux(mu, sigma, w_sub)


class DeepEnsembleBaseline(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        feat_dropout: float = 0.45,
        n_members: int = 5,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.n_members = int(n_members)
        self.members = nn.ModuleList([
            ConcatMLPBaseline(
                dims=dims,
                task_type=task_type,
                y_min=y_min,
                y_max=y_max,
                num_thresholds=num_thresholds,
                feat_dropout=feat_dropout,
            )
            for _ in range(self.n_members)
        ])

    @torch.no_grad()
    def set_target_stats(self, mean: float, std: float) -> None:
        super().set_target_stats(mean, std)
        for mem in self.members:
            mem.set_target_stats(mean, std)

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        mem_aux_list: List[dict] = []
        for mem in self.members:
            _, aux_e = mem(batch, active_mods=active_mods, eval_mod_mask=eval_mod_mask)
            mem_aux_list.append(aux_e)

        w_sub = mem_aux_list[0]["w_sub"]

        if self.task_type == "binary":
            probs_e = torch.stack([a["pred"] for a in mem_aux_list], dim=0)
            p_bar = probs_e.mean(dim=0)
            var_alea = (probs_e * (1.0 - probs_e)).mean(dim=0)
            var_disagree = (probs_e - p_bar.unsqueeze(0)).pow(2).mean(dim=0)
            sig = torch.sqrt((var_alea + var_disagree).clamp(min=1e-6))
            logit = torch.logit(p_bar.clamp(1e-6, 1.0 - 1e-6))
            return self._build_binary_aux(logit, w_sub, sigma_total_override=sig, var_alea=var_alea, var_disagree=var_disagree)

        mu_e = torch.stack([a["raw_mu"] for a in mem_aux_list], dim=0)
        sig_e = torch.stack([a["raw_sigma"] for a in mem_aux_list], dim=0)
        probs_e = torch.stack([a["probs"] for a in mem_aux_list], dim=0)

        mu_bar = mu_e.mean(dim=0)
        var_alea = sig_e.pow(2).mean(dim=0)
        var_disagree = (mu_e - mu_bar.unsqueeze(0)).pow(2).mean(dim=0)
        sigma_mix = torch.sqrt((var_alea + var_disagree).clamp(min=1e-4))
        probs_mix = probs_e.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        logits_mix = torch.logit(probs_mix)

        y_grid = self.y_grid.to(device=mu_bar.device, dtype=mu_bar.dtype)
        q_0 = (1.0 - probs_mix[:, :1]).clamp(min=0.0)
        q_mid = (probs_mix[:, :-1] - probs_mix[:, 1:]).clamp(min=0.0)
        q_K = probs_mix[:, -1:].clamp(min=0.0)
        q_raw = torch.cat([q_0, q_mid, q_K], dim=-1)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = torch.cumsum(q, dim=-1)

        pred_out = mu_bar.clamp(min=self.y_min, max=self.y_max)
        q05 = torch.minimum(_interp_quantile(cdf, y_grid, 0.05).clamp(min=self.y_min, max=self.y_max), pred_out)
        q95 = torch.maximum(_interp_quantile(cdf, y_grid, 0.95).clamp(min=self.y_min, max=self.y_max), pred_out)
        sigma_total = sigma_mix / self.y_std.to(device=sigma_mix.device, dtype=sigma_mix.dtype).clamp(min=1e-5)

        aux = {
            "pred": pred_out,
            "raw_mu": mu_bar,
            "raw_sigma": sigma_mix,
            "probs": probs_mix,
            "logits": logits_mix,
            "y_std_pred": sigma_mix,
            "sigma_total": sigma_total,
            "var_alea": var_alea,
            "var_epi": var_disagree,
            "var_disagree": var_disagree,
            "q05": q05,
            "q95": q95,
            "w_sub": w_sub,
            "w_sub_lat": w_sub,
            "syn_ratio": torch.zeros_like(pred_out),
            "delta_syn_abs": torch.zeros_like(pred_out),
        }
        return pred_out, aux


class MCDropoutBaseline(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        feat_dropout: float = 0.45,
        hidden_dim: int = 64,
        n_mc_samples: int = 30,
        mc_seed: int = 777,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.n_mc_samples = int(n_mc_samples)
        self.mc_seed = int(mc_seed)
        self.backbone = ConcatMLPBaseline(
            dims=dims,
            task_type=task_type,
            y_min=y_min,
            y_max=y_max,
            num_thresholds=num_thresholds,
            feat_dropout=feat_dropout,
            hidden_dim=hidden_dim,
        )

    @torch.no_grad()
    def set_target_stats(self, mean: float, std: float) -> None:
        super().set_target_stats(mean, std)
        self.backbone.set_target_stats(mean, std)

    def _enable_dropout_only(self) -> None:
        self.backbone.eval()
        for mod in self.backbone.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        if self.training:
            return self.backbone(batch, active_mods=active_mods, eval_mod_mask=eval_mod_mask)

        cpu_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.mc_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.mc_seed)

        try:
            self._enable_dropout_only()
            with torch.no_grad():
                t_raw_mu: List[torch.Tensor] = []
                t_raw_sig: List[torch.Tensor] = []
                t_probs: List[torch.Tensor] = []
                w_sub: Optional[torch.Tensor] = None
                for _ in range(self.n_mc_samples):
                    _, aux_t = self.backbone(batch, active_mods=active_mods, eval_mod_mask=eval_mod_mask)
                    t_raw_mu.append(aux_t["raw_mu"].detach().float().view(-1))
                    t_raw_sig.append(aux_t["raw_sigma"].detach().float().view(-1))
                    t_probs.append(aux_t["probs"].detach().float())
                    if w_sub is None:
                        w_sub = aux_t["w_sub"].detach()
        finally:
            self.backbone.eval()
            torch.random.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

        assert w_sub is not None
        if self.task_type == "binary":
            p_t = torch.stack([torch.sigmoid(m) for m in t_raw_mu], dim=0)
            p_bar = p_t.mean(dim=0)
            var_alea = (p_t * (1.0 - p_t)).mean(dim=0)
            var_disagree = (p_t - p_bar.unsqueeze(0)).pow(2).mean(dim=0)
            sig = torch.sqrt((var_alea + var_disagree).clamp(min=1e-6))
            logit = torch.logit(p_bar.clamp(1e-6, 1.0 - 1e-6))
            return self._build_binary_aux(logit, w_sub, sigma_total_override=sig, var_alea=var_alea, var_disagree=var_disagree)

        mu_t = torch.stack(t_raw_mu, dim=0)
        sig_t = torch.stack(t_raw_sig, dim=0)
        pr_t = torch.stack(t_probs, dim=0)

        mu_bar = mu_t.mean(dim=0)
        var_alea = sig_t.pow(2).mean(dim=0)
        var_disagree = (mu_t - mu_bar.unsqueeze(0)).pow(2).mean(dim=0)
        sigma_mix = torch.sqrt((var_alea + var_disagree).clamp(min=1e-4))
        probs_mix = pr_t.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        logits_mix = torch.logit(probs_mix)

        y_grid = self.y_grid.to(device=mu_bar.device, dtype=mu_bar.dtype)
        q_0 = (1.0 - probs_mix[:, :1]).clamp(min=0.0)
        q_mid = (probs_mix[:, :-1] - probs_mix[:, 1:]).clamp(min=0.0)
        q_K = probs_mix[:, -1:].clamp(min=0.0)
        q_raw = torch.cat([q_0, q_mid, q_K], dim=-1)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = torch.cumsum(q, dim=-1)

        pred_out = mu_bar.clamp(min=self.y_min, max=self.y_max)
        q05 = torch.minimum(_interp_quantile(cdf, y_grid, 0.05).clamp(min=self.y_min, max=self.y_max), pred_out)
        q95 = torch.maximum(_interp_quantile(cdf, y_grid, 0.95).clamp(min=self.y_min, max=self.y_max), pred_out)
        sigma_total = sigma_mix / self.y_std.to(device=sigma_mix.device, dtype=sigma_mix.dtype).clamp(min=1e-5)

        aux = {
            "pred": pred_out,
            "raw_mu": mu_bar,
            "raw_sigma": sigma_mix,
            "probs": probs_mix,
            "logits": logits_mix,
            "y_std_pred": sigma_mix,
            "sigma_total": sigma_total,
            "var_alea": var_alea,
            "var_epi": var_disagree,
            "var_disagree": var_disagree,
            "q05": q05,
            "q95": q95,
            "w_sub": w_sub,
            "w_sub_lat": w_sub,
            "syn_ratio": torch.zeros_like(pred_out),
            "delta_syn_abs": torch.zeros_like(pred_out),
        }
        return pred_out, aux


class BaselineLoss(nn.Module):


    def __init__(self, task_type: str = "regression"):
        super().__init__()
        self.task_type = str(task_type).strip().lower()

    def forward(self, aux: dict, target: torch.Tensor) -> torch.Tensor:
        y = target.view(-1).float()
        if self.task_type == "binary":
            logit = aux["raw_mu"].view(-1).float()
            return F.binary_cross_entropy_with_logits(logit, y)
        mu = aux["raw_mu"].view(-1).float()
        sigma = aux["raw_sigma"].view(-1).float().clamp(min=1e-4)
        nll = 0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(sigma) + ((y - mu) / sigma).pow(2))
        return nll.mean()


def build_baseline_model(
    name: str,
    dims: Dict[str, int],
    task_type: str = "regression",
    y_min: float = 0.0,
    y_max: float = 24.0,
    num_thresholds: Optional[int] = None,
    feat_dropout: float = 0.45,
) -> nn.Module:
    key = str(name).strip().lower()
    if key == "ridge":
        return MultimodalRidgeBaseline(dims, task_type, y_min, y_max, num_thresholds, feat_dropout)
    if key == "concat_mlp":
        return ConcatMLPBaseline(dims, task_type, y_min, y_max, num_thresholds, feat_dropout)
    if key == "late_softmax":
        return LateSoftmaxBaseline(dims, task_type, y_min, y_max, num_thresholds, feat_dropout)
    if key == "mult_attn":
        return MultAttnBaseline(dims, task_type, y_min, y_max, num_thresholds, feat_dropout)
    if key == "deep_ensemble":
        return DeepEnsembleBaseline(dims, task_type, y_min, y_max, num_thresholds, feat_dropout)
    if key == "mc_dropout":
        return MCDropoutBaseline(dims, task_type, y_min, y_max, num_thresholds, feat_dropout)
    raise ValueError(f"Unknown baseline {name!r}; expected one of {BASELINE_NAMES}.")
