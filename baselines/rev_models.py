import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import t as student_t_dist

from baselines.models import (
    _BaselineMixin,
    _interp_quantile,
    _pool_subject_means,
    _resolve_eff_masks,
)


def _build_student_t_aux_np(
    mu: np.ndarray,
    scale: np.ndarray,
    df: np.ndarray,
    taus: np.ndarray,
    y_grid: np.ndarray,
    y_min: float,
    y_max: float,
    y_std: float,
):

    sc = np.maximum(scale, 1e-4)
    nu = np.maximum(df, 2.01)

    z = (taus[None, :] - mu[:, None]) / sc[:, None]
    probs = np.clip(1.0 - student_t_dist.cdf(z, df=nu[:, None]), 1e-6, 1.0 - 1e-6)
    q0 = np.clip(1.0 - probs[:, :1], 0.0, 1.0)
    qm = np.clip(probs[:, :-1] - probs[:, 1:], 0.0, 1.0)
    qk = np.clip(probs[:, -1:], 0.0, 1.0)
    q = np.concatenate([q0, qm, qk], axis=1)
    q = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
    cdf = np.cumsum(q, axis=1)

    def _q_interp(alpha):
        out = np.zeros(len(mu), dtype=np.float64)
        for i in range(len(mu)):
            out[i] = float(np.interp(alpha, np.concatenate([[0.0], cdf[i]]), np.concatenate([[y_grid[0]], y_grid])))
        return np.clip(out, y_min, y_max)

    pred = np.clip(mu, y_min, y_max)
    q05 = np.minimum(_q_interp(0.05), pred)
    q95 = np.maximum(_q_interp(0.95), pred)

    sig_tot = sc * np.sqrt(nu / np.maximum(nu - 2.0, 1e-3))
    return pred, probs, q05, q95, sig_tot, sig_tot / max(y_std, 1e-5)


class FlexConcatMLP(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        hidden_dim: int = 64,
        dropout: float = 0.45,
        head_mode: str = "gauss",
        extra_in_dim: int = 0,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.head_mode = str(head_mode)
        self.extra_in_dim = int(extra_in_dim)
        tot_dim = sum(self.dims[m] for m in self.modalities) + self.extra_in_dim
        self.in_proj = nn.Sequential(
            nn.Linear(tot_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        out_dim = 1 if (self.task_type == "binary" or self.head_mode == "mse") else 2
        self.head = nn.Linear(self.hidden_dim, out_dim)
        self.register_buffer("sigma_oof", torch.tensor(3.5, dtype=torch.float32))

    @torch.no_grad()
    def set_sigma_oof(self, s: float) -> None:
        self.sigma_oof.fill_(max(float(s), 0.1))

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
        extra_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = self.head.weight.device
        dtype = self.head.weight.dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)
        parts = [pooled[m] for m in self.modalities]
        if self.extra_in_dim > 0:
            if extra_feat is None:
                extra_feat = torch.zeros(parts[0].size(0), self.extra_in_dim, device=device, dtype=dtype)
            parts.append(extra_feat.to(device=device, dtype=dtype))
        x_cat = torch.cat(parts, dim=-1)
        h = self.in_proj(x_cat)
        h = h + self.res_block(h)
        out = self.head(h)
        w_sub = avail_sub.to(dtype)
        w_sub = w_sub / w_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if self.task_type == "binary":
            return self._build_binary_aux(out.squeeze(-1), w_sub)
        if self.head_mode == "mse":
            mu = out[:, 0]
            sig = self.sigma_oof.to(device=device, dtype=dtype).expand_as(mu)
            return self._build_gaussian_aux(mu, sig, w_sub)
        mu = out[:, 0]
        sig = F.softplus(out[:, 1]) + 0.1
        return self._build_gaussian_aux(mu, sig, w_sub)


class FlexMultAttn(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        d_model: int = 32,
        nhead: int = 2,
        dropout: float = 0.45,
        head_mode: str = "gauss",
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.d_model = int(d_model)
        self.head_mode = str(head_mode)
        self.mod_projs = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(self.dims[m], self.d_model),
                nn.LayerNorm(self.d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            for m in self.modalities
        })
        self.mod_type_emb = nn.Parameter(torch.zeros(len(self.modalities), self.d_model))
        nn.init.normal_(self.mod_type_emb, std=0.02)
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=self.d_model * 2,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        out_dim = 1 if (self.task_type == "binary" or self.head_mode == "mse") else 2
        self.head = nn.Linear(self.d_model, out_dim)
        self.register_buffer("sigma_oof", torch.tensor(3.5, dtype=torch.float32))

    @torch.no_grad()
    def set_sigma_oof(self, s: float) -> None:
        self.sigma_oof.fill_(max(float(s), 0.1))

    def forward(self, batch: dict, active_mods=None, eval_mod_mask=None):
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        tok_list, mask_list, avail_list = [], [], []
        for m in eff_mods:
            m_idx = self.modalities.index(m)
            em = eff_masks[m]
            hm = self.mod_projs[m](clean_x[m]) + self.mod_type_emb[m_idx].view(1, 1, -1)
            hm = hm * em.unsqueeze(-1).to(hm.dtype)
            tok_list.append(hm); mask_list.append(em); avail_list.append(em.any(dim=1))
        tokens = torch.cat(tok_list, dim=1)
        valid_tok = torch.cat(mask_list, dim=1)
        any_valid = valid_tok.any(dim=1)
        safe_pad = ~valid_tok
        if (~any_valid).any():
            safe_pad = safe_pad.clone()
            safe_pad[~any_valid, 0] = False
        enc = torch.nan_to_num(self.attn_layer(tokens, src_key_padding_mask=safe_pad), nan=0.0, posinf=0.0, neginf=0.0)
        vf = valid_tok.unsqueeze(-1).to(enc.dtype)
        pooled = self.out_norm((enc * vf).sum(dim=1) / vf.sum(dim=1).clamp(min=1.0)) * any_valid.unsqueeze(-1).to(enc.dtype)
        out = self.head(pooled)
        avail_sub = torch.stack(avail_list, dim=-1).to(out.dtype)
        w_sub = avail_sub / avail_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)
        if self.task_type == "binary":
            return self._build_binary_aux(out.squeeze(-1), w_sub)
        if self.head_mode == "mse":
            mu = out[:, 0]
            sig = self.sigma_oof.to(device=out.device, dtype=out.dtype).expand_as(mu)
            return self._build_gaussian_aux(mu, sig, w_sub)
        mu = out[:, 0]
        sig = F.softplus(out[:, 1]) + 0.1
        return self._build_gaussian_aux(mu, sig, w_sub)


class FlexDeepEnsemble(_BaselineMixin):


    def __init__(
        self,
        dims: Dict[str, int],
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        hidden_dim: int = 64,
        dropout: float = 0.45,
        head_mode: str = "bnll",
        n_members: int = 5,
    ):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.n_members = int(n_members)
        self.head_mode = str(head_mode)
        self.members = nn.ModuleList([
            FlexConcatMLP(dims, task_type, y_min, y_max, num_thresholds, hidden_dim, dropout, head_mode)
            for _ in range(self.n_members)
        ])

    @torch.no_grad()
    def set_target_stats(self, mean: float, std: float) -> None:
        super().set_target_stats(mean, std)
        for mem in self.members:
            mem.set_target_stats(mean, std)

    @torch.no_grad()
    def set_sigma_oof(self, s: float) -> None:
        for mem in self.members:
            mem.set_sigma_oof(s)

    def forward(self, batch: dict, active_mods=None, eval_mod_mask=None):
        aux_list = [mem(batch, active_mods=active_mods, eval_mod_mask=eval_mod_mask)[1] for mem in self.members]
        w_sub = aux_list[0]["w_sub"]
        if self.task_type == "binary":
            probs_e = torch.stack([a["pred"] for a in aux_list], dim=0)
            p_bar = probs_e.mean(dim=0)
            va = (probs_e * (1.0 - probs_e)).mean(dim=0)
            vd = (probs_e - p_bar.unsqueeze(0)).pow(2).mean(dim=0)
            sig = torch.sqrt((va + vd).clamp(min=1e-6))
            logit = torch.logit(p_bar.clamp(1e-6, 1.0 - 1e-6))
            return self._build_binary_aux(logit, w_sub, sigma_total_override=sig, var_alea=va, var_disagree=vd)
        mu_e = torch.stack([a["raw_mu"] for a in aux_list], dim=0)
        sig_e = torch.stack([a["raw_sigma"] for a in aux_list], dim=0)
        probs_e = torch.stack([a["probs"] for a in aux_list], dim=0)
        mu_bar = mu_e.mean(dim=0)
        va = sig_e.pow(2).mean(dim=0)
        vd = (mu_e - mu_bar.unsqueeze(0)).pow(2).mean(dim=0)
        sig_mix = torch.sqrt((va + vd).clamp(min=1e-4))
        probs_mix = probs_e.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        logits_mix = torch.logit(probs_mix)
        y_grid = self.y_grid.to(device=mu_bar.device, dtype=mu_bar.dtype)
        q_raw = torch.cat([(1.0 - probs_mix[:, :1]).clamp(min=0.0), (probs_mix[:, :-1] - probs_mix[:, 1:]).clamp(min=0.0), probs_mix[:, -1:].clamp(min=0.0)], dim=-1)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = torch.cumsum(q, dim=-1)
        pred_out = mu_bar.clamp(min=self.y_min, max=self.y_max)
        q05 = torch.minimum(_interp_quantile(cdf, y_grid, 0.05).clamp(min=self.y_min, max=self.y_max), pred_out)
        q95 = torch.maximum(_interp_quantile(cdf, y_grid, 0.95).clamp(min=self.y_min, max=self.y_max), pred_out)
        aux = {
            "pred": pred_out, "raw_mu": mu_bar, "raw_sigma": sig_mix, "probs": probs_mix, "logits": logits_mix,
            "y_std_pred": sig_mix, "sigma_total": sig_mix / self.y_std.to(device=sig_mix.device, dtype=sig_mix.dtype).clamp(min=1e-5),
            "var_alea": va, "var_epi": vd, "var_disagree": vd, "q05": q05, "q95": q95,
            "w_sub": w_sub, "w_sub_lat": w_sub, "syn_ratio": torch.zeros_like(pred_out), "delta_syn_abs": torch.zeros_like(pred_out),
        }
        return pred_out, aux


class FlexMCDropout(_BaselineMixin):


    def __init__(self, dims, task_type="regression", y_min=0.0, y_max=24.0, num_thresholds=None, hidden_dim=64, dropout=0.45, head_mode="mse", n_mc_samples=30, mc_seed=777):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        self.n_mc_samples = int(n_mc_samples)
        self.mc_seed = int(mc_seed)
        self.backbone = FlexConcatMLP(dims, task_type, y_min, y_max, num_thresholds, hidden_dim, dropout, head_mode)

    @torch.no_grad()
    def set_target_stats(self, mean: float, std: float) -> None:
        super().set_target_stats(mean, std)
        self.backbone.set_target_stats(mean, std)

    @torch.no_grad()
    def set_sigma_oof(self, s: float) -> None:
        self.backbone.set_sigma_oof(s)

    def forward(self, batch: dict, active_mods=None, eval_mod_mask=None):
        if self.training:
            return self.backbone(batch, active_mods=active_mods, eval_mod_mask=eval_mod_mask)
        cpu_st = torch.random.get_rng_state()
        cuda_st = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.mc_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.mc_seed)
        try:
            self.backbone.eval()
            for mod in self.backbone.modules():
                if isinstance(mod, nn.Dropout):
                    mod.train()
            with torch.no_grad():
                mus, sigs, prs = [], [], []
                w_sub = None
                for _ in range(self.n_mc_samples):
                    _, a = self.backbone(batch, active_mods=active_mods, eval_mod_mask=eval_mod_mask)
                    mus.append(a["raw_mu"].float().view(-1))
                    sigs.append(a["raw_sigma"].float().view(-1))
                    prs.append(a["probs"].float())
                    if w_sub is None:
                        w_sub = a["w_sub"]
        finally:
            self.backbone.eval()
            torch.random.set_rng_state(cpu_st)
            if cuda_st is not None:
                torch.cuda.set_rng_state_all(cuda_st)
        mu_t = torch.stack(mus, dim=0); sig_t = torch.stack(sigs, dim=0); pr_t = torch.stack(prs, dim=0)
        mu_bar = mu_t.mean(dim=0)
        va = sig_t.pow(2).mean(dim=0)
        vd = (mu_t - mu_bar.unsqueeze(0)).pow(2).mean(dim=0)
        sig_mix = torch.sqrt((va + vd).clamp(min=1e-4))
        probs_mix = pr_t.mean(dim=0).clamp(1e-6, 1.0 - 1e-6)
        logits_mix = torch.logit(probs_mix)
        y_grid = self.y_grid.to(device=mu_bar.device, dtype=mu_bar.dtype)
        q_raw = torch.cat([(1.0 - probs_mix[:, :1]).clamp(min=0.0), (probs_mix[:, :-1] - probs_mix[:, 1:]).clamp(min=0.0), probs_mix[:, -1:].clamp(min=0.0)], dim=-1)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cdf = torch.cumsum(q, dim=-1)
        pred_out = mu_bar.clamp(min=self.y_min, max=self.y_max)
        q05 = torch.minimum(_interp_quantile(cdf, y_grid, 0.05).clamp(min=self.y_min, max=self.y_max), pred_out)
        q95 = torch.maximum(_interp_quantile(cdf, y_grid, 0.95).clamp(min=self.y_min, max=self.y_max), pred_out)
        aux = {
            "pred": pred_out, "raw_mu": mu_bar, "raw_sigma": sig_mix, "probs": probs_mix, "logits": logits_mix,
            "y_std_pred": sig_mix, "sigma_total": sig_mix / self.y_std.to(device=sig_mix.device, dtype=sig_mix.dtype).clamp(min=1e-5),
            "var_alea": va, "var_epi": vd, "var_disagree": vd, "q05": q05, "q95": q95,
            "w_sub": w_sub, "w_sub_lat": w_sub, "syn_ratio": torch.zeros_like(pred_out), "delta_syn_abs": torch.zeros_like(pred_out),
        }
        return pred_out, aux


class EvidentialNIGBaseline(_BaselineMixin):


    def __init__(self, dims, y_min=0.0, y_max=24.0, num_thresholds=24, hidden_dim=64, dropout=0.45):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, "regression", y_min, y_max, num_thresholds)
        tot_dim = sum(self.dims[m] for m in self.modalities)
        h = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(tot_dim, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(float(dropout)),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(float(dropout)),
            nn.Linear(h, 4),
        )

    def forward(self, batch: dict, active_mods=None, eval_mod_mask=None):
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)
        x_cat = torch.cat([pooled[m] for m in self.modalities], dim=-1)
        out = self.net(x_cat)
        gamma = out[:, 0]
        v = F.softplus(out[:, 1]) + 1e-3
        alpha = F.softplus(out[:, 2]) + 1.05
        beta = F.softplus(out[:, 3]) + 0.05

        scale = torch.sqrt((beta * (1.0 + v) / (v * alpha)).clamp(min=1e-4, max=900.0))
        df = 2.0 * alpha
        sig_tot = torch.sqrt((beta * (1.0 + v) / (v * (alpha - 1.0).clamp(min=0.05))).clamp(min=1e-2, max=900.0))
        w_sub = avail_sub.to(dtype)
        w_sub = w_sub / w_sub.sum(dim=-1, keepdim=True).clamp(min=1.0)

        pred_out, aux = self._build_gaussian_aux(gamma, sig_tot, w_sub, var_alea=(beta / (alpha - 1.0).clamp(min=0.05)), var_disagree=(beta / (v * (alpha - 1.0).clamp(min=0.05))))
        aux["nig_gamma"] = gamma; aux["nig_v"] = v; aux["nig_alpha"] = alpha; aux["nig_beta"] = beta
        aux["t_scale"] = scale; aux["t_df"] = df
        return pred_out, aux


def evidential_nig_loss(aux: dict, y: torch.Tensor, evid_reg: float = 0.01) -> torch.Tensor:
    y = y.view(-1).float()
    gamma = aux["nig_gamma"].float()
    v = aux["nig_v"].float()
    alpha = aux["nig_alpha"].float()
    beta = aux["nig_beta"].float()
    two_b_1_v = 2.0 * beta * (1.0 + v)
    nll = (
        0.5 * torch.log(math.pi / v)
        - alpha * torch.log(two_b_1_v)
        + (alpha + 0.5) * torch.log(v * (y - gamma).pow(2) + two_b_1_v)
        + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5)
    )
    reg = torch.abs(y - gamma) * (2.0 * v + alpha)
    return (nll + float(evid_reg) * reg).mean()


class IndepPrecisionFusionBaseline(_BaselineMixin):


    def __init__(self, dims, task_type="regression", y_min=0.0, y_max=24.0, num_thresholds=24, hidden_dim=32, dropout=0.45):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, task_type, y_min, y_max, num_thresholds)
        h = int(hidden_dim)
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(self.dims[m], h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(float(dropout)))
            for m in self.modalities
        })
        self.heads = nn.ModuleDict({m: nn.Linear(h, 2) for m in self.modalities})

    def forward(self, batch: dict, active_mods=None, eval_mod_mask=None):
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)
        mus, taus = [], []
        for m in eff_mods:
            out_m = self.heads[m](self.encoders[m](pooled[m]))
            mus.append(out_m[:, 0])
            sig_m = F.softplus(out_m[:, 1]) + 0.1
            taus.append(1.0 / sig_m.pow(2))
        mu_st = torch.stack(mus, dim=-1)
        tau_st = torch.stack(taus, dim=-1) * avail_sub.to(dtype)
        tau_sum = tau_st.sum(dim=-1).clamp(min=1e-6)
        w_sub = tau_st / tau_sum.unsqueeze(-1)
        mu_f = (w_sub * mu_st).sum(dim=-1)
        va = 1.0 / tau_sum
        vd = (w_sub * (mu_st - mu_f.unsqueeze(-1)).pow(2)).sum(dim=-1)
        sig = torch.sqrt((va + vd).clamp(min=1e-4))
        return self._build_gaussian_aux(mu_f, sig, w_sub, var_alea=va, var_disagree=vd)


class TMCBaseline(_BaselineMixin):


    def __init__(self, dims, hidden_dim=64, dropout=0.45):
        super().__init__()
        self._init_head_buffers(tuple(dims.keys()), dims, "binary", 0.0, 1.0, 1)
        h = int(hidden_dim)
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(self.dims[m], h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(float(dropout)),
                nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(float(dropout)),
                nn.Linear(h, 2),
            )
            for m in self.modalities
        })

    @staticmethod
    def _ds_combine_two(b1, u1, b2, u2):

        bb = b1.unsqueeze(-1) * b2.unsqueeze(-2)
        C = bb[:, 0, 1] + bb[:, 1, 0]
        denom = (1.0 - C).clamp(min=1e-6)
        b_new = (torch.diagonal(bb, dim1=-2, dim2=-1) + b1 * u2.unsqueeze(-1) + b2 * u1.unsqueeze(-1)) / denom.unsqueeze(-1)
        u_new = (u1 * u2) / denom
        return b_new, u_new

    def forward(self, batch: dict, active_mods=None, eval_mod_mask=None):
        eff_mods, clean_x, eff_masks, _ = _resolve_eff_masks(batch, self.modalities, active_mods, eval_mod_mask)
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pooled, avail_sub = _pool_subject_means(self.modalities, self.dims, eff_mods, clean_x, eff_masks, device, dtype)
        alphas_m = {}
        b_comb = None; u_comb = None
        w_list = []
        for idx, m in enumerate(eff_mods):
            ev = F.softplus(self.encoders[m](pooled[m]))
            al = ev + 1.0
            S = al.sum(dim=-1)
            b = ev / S.unsqueeze(-1)
            u = 2.0 / S
            av = avail_sub[:, idx]

            b = torch.where(av.unsqueeze(-1), b, torch.zeros_like(b))
            u = torch.where(av, u, torch.ones_like(u))
            alphas_m[m] = (al, av)
            w_list.append((1.0 - u) * av.to(dtype))
            if b_comb is None:
                b_comb, u_comb = b, u
            else:
                b_comb, u_comb = self._ds_combine_two(b_comb, u_comb, b, u)
        S_comb = 2.0 / u_comb.clamp(min=1e-6)
        alpha_comb = b_comb * S_comb.unsqueeze(-1) + 1.0
        p1 = alpha_comb[:, 1] / alpha_comb.sum(dim=-1).clamp(min=1e-6)
        logit = torch.logit(p1.clamp(1e-6, 1.0 - 1e-6))
        w_st = torch.stack(w_list, dim=-1)
        w_sub = w_st / w_st.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        _, aux = self._build_binary_aux(logit, w_sub, sigma_total_override=u_comb, var_alea=p1 * (1.0 - p1), var_disagree=u_comb)
        aux["tmc_alpha_comb"] = alpha_comb
        aux["tmc_alphas_m"] = alphas_m
        return p1, aux


def tmc_loss(aux: dict, target: torch.Tensor, epoch: int, anneal_epochs: int = 10) -> torch.Tensor:
    y = F.one_hot(target.view(-1).long().clamp(0, 1), num_classes=2).float()
    lam = min(1.0, float(epoch) / float(max(anneal_epochs, 1)))

    def _edl_loss(alpha):
        S = alpha.sum(dim=-1, keepdim=True)

        ace = (y * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)

        a_tilde = y + (1.0 - y) * alpha
        St = a_tilde.sum(dim=-1, keepdim=True)
        kl = (
            torch.lgamma(St.squeeze(-1)) - math.lgamma(2.0) - torch.lgamma(a_tilde).sum(dim=-1)
            + ((a_tilde - 1.0) * (torch.digamma(a_tilde) - torch.digamma(St))).sum(dim=-1)
        )
        return ace + lam * kl

    loss = _edl_loss(aux["tmc_alpha_comb"].float())
    n_m = 0
    m_loss = torch.zeros_like(loss)
    for m, (al_m, av_m) in aux["tmc_alphas_m"].items():
        if av_m.any():
            m_loss = m_loss + _edl_loss(al_m.float()) * av_m.float()
            n_m += 1
    if n_m > 0:
        loss = loss + m_loss / float(n_m)
    return loss.mean()


def beta_nll_loss(aux: dict, target: torch.Tensor, beta: float = 0.5) -> torch.Tensor:

    y = target.view(-1).float()
    mu = aux["raw_mu"].view(-1).float()
    sig = aux["raw_sigma"].view(-1).float().clamp(min=1e-4)
    nll = 0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(sig) + ((y - mu) / sig).pow(2))
    weight = sig.detach().pow(2.0 * float(beta))
    return (weight * nll).mean()
