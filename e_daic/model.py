import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_softmax(
    logits: torch.Tensor,
    valid_mask: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:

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


def batch_ccc(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:

    p = pred.view(-1).float()
    t = target.view(-1).float()
    if t.numel() < 4:
        return pred.new_tensor(1.0)

    t_mean = t.mean()
    t_var = ((t - t_mean) ** 2).mean()
    if float(t_var.detach().item()) < 1e-6:
        return pred.new_tensor(1.0)

    p_mean = p.mean()
    p_var = ((p - p_mean) ** 2).mean()
    cov = ((p - p_mean) * (t - t_mean)).mean()
    ccc = (2.0 * cov) / (p_var + t_var + (p_mean - t_mean) ** 2 + eps)
    return ccc.to(pred.dtype)


def _solve_spd_ones(Sigma_S: torch.Tensor) -> torch.Tensor:

    orig_dtype = Sigma_S.dtype
    k = Sigma_S.size(-1)
    if k == 1:
        return torch.ones(Sigma_S.shape[:-1], device=Sigma_S.device, dtype=orig_dtype)

    S64 = Sigma_S.double()
    if k == 2:
        a = S64[..., 0, 0]
        b = S64[..., 0, 1]
        c = S64[..., 1, 1]
        det = (a * c - b * b).clamp(min=1e-10)
        u = torch.stack([(c - b) / det, (a - b) / det], dim=-1)
        return u.to(orig_dtype)

    if k == 3:
        a = S64[..., 0, 0]
        b = S64[..., 0, 1]
        c = S64[..., 0, 2]
        d = S64[..., 1, 1]
        e = S64[..., 1, 2]
        f = S64[..., 2, 2]

        C00 = d * f - e * e
        C01 = c * e - b * f
        C02 = b * e - c * d
        C11 = a * f - c * c
        C12 = b * c - a * e
        C22 = a * d - b * b

        det = (a * C00 + b * C01 + c * C02).clamp(min=1e-10)
        u0 = (C00 + C01 + C02) / det
        u1 = (C01 + C11 + C12) / det
        u2 = (C02 + C12 + C22) / det
        return torch.stack([u0, u1, u2], dim=-1).to(orig_dtype)

    ones_64 = torch.ones(*S64.shape[:-1], 1, device=S64.device, dtype=torch.float64)
    return torch.linalg.solve(S64, ones_64).squeeze(-1).to(orig_dtype)


def _invert_spd_corr(R_S: torch.Tensor) -> torch.Tensor:

    k = int(R_S.size(-1))
    device = R_S.device
    if k == 1:
        return torch.ones((1, 1), device=device, dtype=torch.float64)

    R64 = R_S.double()
    R64 = 0.5 * (R64 + R64.T)
    if k == 2:
        a = R64[0, 0]
        b = R64[0, 1]
        c = R64[1, 1]
        det = (a * c - b * b).clamp(min=1e-8)
        row0 = torch.stack([c, -b], dim=0)
        row1 = torch.stack([-b, a], dim=0)
        return torch.stack([row0, row1], dim=0) / det

    if k == 3:
        a = R64[0, 0]
        b = R64[0, 1]
        c = R64[0, 2]
        d = R64[1, 1]
        e = R64[1, 2]
        f = R64[2, 2]

        C00 = d * f - e * e
        C01 = c * e - b * f
        C02 = b * e - c * d
        C11 = a * f - c * c
        C12 = b * c - a * e
        C22 = a * d - b * b

        det = (a * C00 + b * C01 + c * C02).clamp(min=1e-8)
        row0 = torch.stack([C00, C01, C02], dim=0)
        row1 = torch.stack([C01, C11, C12], dim=0)
        row2 = torch.stack([C02, C12, C22], dim=0)
        return torch.stack([row0, row1, row2], dim=0) / det

    R64 = 0.5 * (R64 + R64.T)
    I_k = torch.eye(k, device=device, dtype=torch.float64)
    return torch.linalg.solve(R64 + 1e-5 * I_k, I_k)


class GaussianEvidenceEncoder(nn.Module):


    def __init__(
        self,
        in_dim: int,
        d_lat: int = 16,
        feat_dropout: float = 0.45,
        use_tmre: bool = True,
    ):
        super().__init__()
        assert int(d_lat) >= 2, f"d_lat must be >= 2, got {d_lat}"
        self.in_dim = int(in_dim)
        self.d_lat = int(d_lat)
        self.feat_dropout = float(feat_dropout)
        _ = use_tmre

        self.in_drop = nn.Dropout(self.feat_dropout)
        self.lat_drop = nn.Dropout(self.feat_dropout)


        self.rkhs_risk = nn.Linear(self.in_dim, 1, bias=False)
        nn.init.zeros_(self.rkhs_risk.weight)
        self.register_buffer("w_risk_anchor", torch.zeros(1, self.in_dim, dtype=torch.float32))


        self.raw_proj = nn.Linear(self.in_dim, self.d_lat, bias=False)
        nn.init.orthogonal_(self.raw_proj.weight)
        self.register_buffer("w0_anchor", self.raw_proj.weight.detach().clone())
        self.lat_norm = nn.LayerNorm(self.d_lat)


        self.nonlin_in = nn.Linear(self.in_dim, self.d_lat)
        nn.init.orthogonal_(self.nonlin_in.weight)
        nn.init.zeros_(self.nonlin_in.bias)
        self.nonlin_norm = nn.LayerNorm(self.d_lat)
        self.nonlin_out = nn.Linear(self.d_lat, self.d_lat, bias=False)
        nn.init.normal_(self.nonlin_out.weight, mean=0.0, std=0.02)
        self.risk_nonlin = nn.Linear(self.d_lat, 1, bias=False)
        nn.init.normal_(self.risk_nonlin.weight, mean=0.0, std=0.02)


        self.temp_norm = nn.LayerNorm(self.d_lat)
        self.register_buffer("tau0_prior", torch.tensor(1.0, dtype=torch.float32))
        self.tau_net = nn.Linear(self.d_lat, 1)
        nn.init.zeros_(self.tau_net.weight)
        nn.init.zeros_(self.tau_net.bias)
        self.use_rbf: bool = False

    @torch.no_grad()
    def configure_rbf_anchor(
        self,
        centers: torch.Tensor,
        gamma: float,
        dual_w: torch.Tensor,
        bias: float,
        loo_preds: Optional[torch.Tensor] = None,
    ) -> None:

        dev = self.raw_proj.weight.device
        dt = self.raw_proj.weight.dtype
        c = centers.detach().to(device=dev, dtype=dt).contiguous()
        dw = dual_w.detach().to(device=dev, dtype=dt).contiguous().view(-1)
        lp = (
            loo_preds.detach().to(device=dev, dtype=dt).contiguous().view(-1)
            if loo_preds is not None
            else torch.zeros(0, device=dev, dtype=dt)
        )
        self.register_buffer("rbf_centers", c)
        self.register_buffer("rbf_c2", c.pow(2).sum(dim=1, keepdim=True).T)
        self.register_buffer("rbf_gamma", torch.tensor(float(gamma), device=dev, dtype=dt))
        self.register_buffer("rbf_dual_anchor", dw)
        self.register_buffer("rbf_bias_anchor", torch.tensor(float(bias), device=dev, dtype=dt))
        self.register_buffer("rbf_loo_preds", lp)
        if not hasattr(self, "rbf_scale"):
            self.rbf_scale = nn.Parameter(torch.tensor(1.0, device=dev, dtype=dt))
        else:
            self.rbf_scale.data.fill_(1.0)
        if not hasattr(self, "rbf_shift"):
            self.rbf_shift = nn.Parameter(torch.tensor(0.0, device=dev, dtype=dt))
        else:
            self.rbf_shift.data.zero_()
        self.rkhs_risk.weight.zero_()
        self.rkhs_risk.weight.requires_grad_(False)
        self.w_risk_anchor.zero_()
        self.risk_nonlin.weight.zero_()
        self.risk_nonlin.weight.requires_grad_(False)
        self.use_rbf = True

    @torch.no_grad()
    def set_prior(self, tau0: float) -> None:
        val = float(tau0)
        if not math.isfinite(val):
            val = 1.0
        self.tau0_prior.fill_(max(val, 1e-6))

    @torch.no_grad()
    def load_risk_anchor(self, w_ridge: Optional[torch.Tensor] = None) -> bool:

        if (
            w_ridge is not None
            and isinstance(w_ridge, torch.Tensor)
            and w_ridge.numel() == self.in_dim
        ):
            w_dev = torch.nan_to_num(
                w_ridge.to(device=self.rkhs_risk.weight.device, dtype=self.rkhs_risk.weight.dtype)
                .contiguous()
                .view(1, self.in_dim),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            self.rkhs_risk.weight.copy_(w_dev)
            self.w_risk_anchor.copy_(w_dev)
            return True
        self.rkhs_risk.weight.zero_()
        self.w_risk_anchor.zero_()
        return False

    @torch.no_grad()
    def load_init_basis(
        self,
        v_top: Optional[torch.Tensor],
        w_ridge: Optional[torch.Tensor] = None,
    ) -> bool:

        loaded = False
        if v_top is not None and isinstance(v_top, torch.Tensor):
            if tuple(v_top.shape) == (self.d_lat, self.in_dim):
                v_dev = torch.nan_to_num(
                    v_top.to(device=self.raw_proj.weight.device, dtype=self.raw_proj.weight.dtype),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                self.raw_proj.weight.copy_(v_dev)
                self.w0_anchor.copy_(v_dev)
                loaded = True
            elif tuple(v_top.shape) == (self.d_lat - 1, self.in_dim):
                v_dev = torch.nan_to_num(
                    v_top.to(device=self.raw_proj.weight.device, dtype=self.raw_proj.weight.dtype),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                self.raw_proj.weight.zero_()
                self.raw_proj.weight[:self.d_lat - 1].copy_(v_dev)
                self.w0_anchor.copy_(self.raw_proj.weight.detach())
                loaded = True

        if not loaded:
            nn.init.orthogonal_(self.raw_proj.weight)
            self.w0_anchor.copy_(self.raw_proj.weight.detach())

        self.load_risk_anchor(w_ridge)
        return loaded

    def proximal_subspace_loss(self) -> torch.Tensor:

        anchor = self.w0_anchor.to(device=self.raw_proj.weight.device, dtype=self.raw_proj.weight.dtype)
        loss_proj = (self.raw_proj.weight - anchor).pow(2).sum() / anchor.pow(2).sum().clamp(min=1e-8)

        if self.use_rbf and hasattr(self, "rbf_scale") and hasattr(self, "rbf_shift"):
            loss_risk = (self.rbf_scale - 1.0).pow(2) + self.rbf_shift.pow(2)
            loss_res = 0.1 * self.nonlin_out.weight.pow(2).mean()
            return loss_proj + loss_risk + loss_res

        r_anchor = self.w_risk_anchor.to(device=self.rkhs_risk.weight.device, dtype=self.rkhs_risk.weight.dtype)
        loss_risk = (self.rkhs_risk.weight - r_anchor).pow(2).sum() / r_anchor.pow(2).sum().clamp(min=1.0)

        loss_res = 0.1 * (self.nonlin_out.weight.pow(2).mean() + self.risk_nonlin.weight.pow(2).mean())
        return loss_proj + loss_risk + loss_res

    def eval_rbf_subject_anchor(self, x_clean: torch.Tensor, eff_mask: torch.Tensor) -> torch.Tensor:

        eff_f = eff_mask.to(x_clean.dtype)
        has_valid = eff_mask.any(dim=-1)
        cnt = eff_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        x_bar = (x_clean.sum(dim=1) / cnt) * has_valid.to(x_clean.dtype).unsqueeze(-1)
        a2 = x_bar.pow(2).sum(dim=1, keepdim=True)
        d2 = (a2 + self.rbf_c2 - 2.0 * (x_bar @ self.rbf_centers.T)).clamp(min=0.0)
        s_raw = torch.exp(-self.rbf_gamma * d2) @ self.rbf_dual_anchor + self.rbf_bias_anchor
        return (self.rbf_scale * s_raw + self.rbf_shift) * has_valid.to(x_clean.dtype)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        sample_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        eff_mask = mask.bool()
        has_valid = eff_mask.any(dim=-1)
        eff_f = eff_mask.to(x.dtype)
        m_f = eff_f.unsqueeze(-1)

        x_clean = torch.where(eff_mask.unsqueeze(-1), x, torch.zeros_like(x))
        if self.training and self.feat_dropout > 0.0:
            keep_prob = 1.0 - self.feat_dropout
            drop_mask = (
                torch.rand((x.size(0), 1, x.size(2)), device=x.device, dtype=x.dtype) < keep_prob
            ).to(x.dtype) / keep_prob
            x_in = (x_clean * drop_mask) * m_f
        else:
            x_in = x_clean

        h_lin = self.lat_norm(self.raw_proj(x_in)) * m_f
        h_nl = self.lat_drop(F.gelu(self.nonlin_norm(self.nonlin_in(x_in)))) * m_f
        if self.use_rbf:
            if (
                self.training
                and sample_idx is not None
                and self.rbf_loo_preds.numel() > 0
                and bool((sample_idx >= 0).all().item())
                and bool((sample_idx < self.rbf_loo_preds.numel()).all().item())
            ):
                s_raw = self.rbf_loo_preds[sample_idx.long().to(self.rbf_loo_preds.device)].to(x.device, x.dtype)
                s_ker = (self.rbf_scale * s_raw + self.rbf_shift) * has_valid.to(x.dtype)
            else:
                s_ker = self.eval_rbf_subject_anchor(x_clean, eff_mask)
            s_turns = s_ker.unsqueeze(-1) * eff_f
        else:
            s_lin = self.rkhs_risk(x_in).squeeze(-1) * eff_f
            s_turns = (s_lin + self.risk_nonlin(h_nl).squeeze(-1)) * eff_f
        h_turns = (h_lin + self.nonlin_out(h_nl)) * m_f
        h_norm = self.temp_norm(h_turns) * m_f

        c0 = math.log(math.e - 1.0)
        tau0 = self.tau0_prior.to(device=x.device, dtype=x.dtype).clamp(min=1e-6)
        tau_scale_raw = F.softplus(c0 + 3.0 * torch.tanh(self.tau_net(h_norm).squeeze(-1) / 3.0))
        tau_scale = torch.where(eff_mask, tau_scale_raw, torch.ones_like(tau_scale_raw))
        tau_turns = (tau0 * tau_scale_raw) * eff_f
        return s_turns, h_turns, tau_turns, tau_scale, has_valid


class TurnCorrelatedPrecisionSynergyFusion(nn.Module):


    def __init__(
        self,
        modalities: Tuple[str, ...],
        d_lat: int = 16,
        lat_dropout: float = 0.45,
        use_synergy: bool = False,
    ):
        super().__init__()
        self.modalities = tuple(modalities)
        self.M = len(self.modalities)
        self.d_lat = int(d_lat)
        self.lat_dropout = float(lat_dropout)
        self.use_synergy = bool(use_synergy)

        self.register_buffer("err_corr_init", torch.eye(self.M, dtype=torch.float32))
        self.register_buffer("err_chol_init", torch.eye(self.M, dtype=torch.float32))
        self.delta_L = nn.Parameter(torch.zeros(self.M, self.M, dtype=torch.float32))

        if self.use_synergy and self.M >= 2:
            self.syn_proj: Optional[nn.ModuleDict] = nn.ModuleDict({
                m: nn.Linear(self.d_lat, self.d_lat, bias=False)
                for m in self.modalities
            })
            for proj_layer in self.syn_proj.values():
                nn.init.orthogonal_(proj_layer.weight)
            self.syn_out: Optional[nn.Linear] = nn.Linear(self.d_lat, 1, bias=False)
            nn.init.zeros_(self.syn_out.weight)
            self.syn_drop: Optional[nn.Dropout] = nn.Dropout(self.lat_dropout)
        else:
            self.syn_proj = None
            self.syn_out = None
            self.syn_drop = None

    @torch.no_grad()
    def set_priors(
        self,
        err_corr: Optional[torch.Tensor] = None,
        tau0_dict: Optional[Dict[str, float]] = None,
    ) -> None:

        _ = tau0_dict
        if err_corr is not None and isinstance(err_corr, torch.Tensor) and self.M > 0:
            if tuple(err_corr.shape) == (self.M, self.M):
                R = torch.nan_to_num(
                    err_corr.detach().to(device=self.err_corr_init.device, dtype=torch.float64),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                R = 0.5 * (R + R.T)
                R.fill_diagonal_(1.0)
                lam_min = float(torch.linalg.eigvalsh(R).min().item())
                if lam_min < 1e-3:
                    I_M = torch.eye(self.M, dtype=torch.float64, device=R.device)
                    alpha = (1e-3 - lam_min) / max(1.0 - lam_min, 1e-12)
                    alpha = min(max(alpha, 0.0), 1.0)
                    R = (1.0 - alpha) * R + alpha * I_M
                    R = 0.5 * (R + R.T)
                    R.fill_diagonal_(1.0)
                L0 = torch.linalg.cholesky(R)
                self.err_corr_init.copy_(R.to(dtype=self.err_corr_init.dtype))
                self.err_chol_init.copy_(L0.to(dtype=self.err_chol_init.dtype))
                self.delta_L.zero_()

    def get_corr_matrix(
        self,
        mod_indices: List[int],
        use_corr: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if (not use_corr) or self.M == 0:
            return torch.eye(len(mod_indices), device=device, dtype=dtype)

        I_M = torch.eye(self.M, device=device, dtype=dtype)
        L = self.err_chol_init.to(device=device, dtype=dtype) + torch.tril(
            self.delta_L.to(device=device, dtype=dtype), diagonal=-1
        )
        C = L @ L.T + 1e-4 * I_M
        inv_std = torch.rsqrt(torch.diagonal(C).clamp(min=1e-8))
        R = C * inv_std.unsqueeze(1) * inv_std.unsqueeze(0)
        R = 0.5 * (R + R.T)
        R = R * (1.0 - I_M) + I_M
        R = 0.999 * R + 0.001 * I_M
        R = 0.5 * (R + R.T)
        R = R * (1.0 - I_M) + I_M

        idx_t = torch.tensor(mod_indices, dtype=torch.long, device=device)
        return R.index_select(0, idx_t).index_select(1, idx_t)

    def structural_prox_loss(self, use_corr: bool = True, use_synergy: bool = False, dl_scale: float = 1.0) -> torch.Tensor:
        device = self.delta_L.device
        dtype = self.delta_L.dtype
        if use_corr and self.M >= 2:

            loss_corr = float(dl_scale) * 0.5 * torch.tril(self.delta_L, diagonal=-1).pow(2).sum()
        else:
            loss_corr = torch.zeros((), device=device, dtype=dtype)

        if use_synergy and self.syn_out is not None:
            loss_syn = self.syn_out.weight.pow(2).mean()
        else:
            loss_syn = torch.zeros((), device=device, dtype=dtype)
        return loss_corr + loss_syn

    def forward(
        self,
        s_stack: torch.Tensor,
        h_stack: torch.Tensor,
        tau_stack: torch.Tensor,
        avail_turns: torch.Tensor,
        eff_mods: List[str],
        mod_indices: List[int],
        use_rel: bool = True,
        use_corr: bool = True,
        use_synergy: Optional[bool] = None,
    ) -> dict:
        eff_use_synergy = self.use_synergy if use_synergy is None else bool(use_synergy)
        B, L, M_eff = s_stack.shape
        device = s_stack.device
        dtype = s_stack.dtype

        R_eff = self.get_corr_matrix(
            mod_indices,
            use_corr=(use_rel and use_corr),
            device=device,
            dtype=dtype,
        )

        if B == 0 or L == 0:
            return {
                "w_opt": torch.zeros((B, L, M_eff), device=device, dtype=dtype),
                "g_rel": torch.zeros((B, L, M_eff), device=device, dtype=dtype),
                "mu_cons": torch.zeros((B, L), device=device, dtype=dtype),
                "delta_syn": torch.zeros((B, L), device=device, dtype=dtype),
                "s_joint": torch.zeros((B, L), device=device, dtype=dtype),
                "var_alea_turn": torch.zeros((B, L), device=device, dtype=dtype),
                "var_epi_turn": torch.zeros((B, L), device=device, dtype=dtype),
                "R_eff": R_eff,
                "turn_has_any": torch.zeros((B, L), device=device, dtype=torch.bool),
            }


        turn_has_any = avail_turns.any(dim=-1)
        turn_has_any_f = turn_has_any.to(dtype)
        avail_f = avail_turns.to(dtype)

        if use_rel:
            sigma2 = torch.where(avail_turns, 1.0 / tau_stack.clamp(min=1e-4), torch.ones_like(tau_stack))
            std_t = torch.sqrt(sigma2.clamp(min=1e-8))
            eye_M = torch.eye(M_eff, device=device, dtype=dtype)
            Sigma_full = (
                std_t.unsqueeze(-1) * R_eff.view(1, 1, M_eff, M_eff) * std_t.unsqueeze(-2)
                + 1e-5 * eye_M.view(1, 1, M_eff, M_eff)
            )

            cand_weights: List[torch.Tensor] = []
            cand_objs: List[torch.Tensor] = []
            zeros_bl = torch.zeros((B, L), device=device, dtype=dtype)

            for mask_int in range(1, 1 << M_eff):
                subset = [bit for bit in range(M_eff) if (mask_int >> bit) & 1]
                k = len(subset)
                if k == 1:
                    w_S = torch.ones((B, L, 1), device=device, dtype=dtype)
                else:
                    s_idx = torch.tensor(subset, dtype=torch.long, device=device)
                    Sigma_S = Sigma_full.index_select(2, s_idx).index_select(3, s_idx)
                    u_S = _solve_spd_ones(Sigma_S)
                    w_S = u_S / u_S.sum(dim=-1, keepdim=True).clamp(min=1e-12)

                feasible = avail_turns[:, :, subset].all(dim=-1) & (w_S >= -1e-6).all(dim=-1)
                pos_map = {m_idx: local_j for local_j, m_idx in enumerate(subset)}
                w_cand = torch.stack(
                    [w_S[..., pos_map[m_idx]] if m_idx in pos_map else zeros_bl for m_idx in range(M_eff)],
                    dim=-1,
                )
                obj_raw = torch.einsum("blm,blmn,bln->bl", w_cand, Sigma_full, w_cand)
                obj_S = torch.where(feasible, obj_raw, torch.full_like(obj_raw, float("inf")))
                cand_weights.append(w_cand)
                cand_objs.append(obj_S)

            all_w = torch.stack(cand_weights, dim=-2)
            all_objs = torch.stack(cand_objs, dim=-1)
            best_idx = torch.argmin(all_objs, dim=-1)
            sel = F.one_hot(best_idx, num_classes=all_objs.size(-1)).to(dtype)
            w_opt = (sel.unsqueeze(-1) * all_w).sum(dim=-2)
            w_opt = w_opt.clamp(min=0.0)
            w_opt = (w_opt / w_opt.sum(dim=-1, keepdim=True).clamp(min=1e-12)) * turn_has_any_f.unsqueeze(-1)
            var_alea_turn = torch.einsum("blm,blmn,bln->bl", w_opt, Sigma_full, w_opt).clamp(min=0.0) * turn_has_any_f
        else:
            w_opt = avail_f / avail_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            var_alea_turn = turn_has_any_f

        mu_cons = (w_opt * s_stack).sum(dim=-1) * turn_has_any_f
        var_epi_turn = (w_opt * (s_stack - mu_cons.unsqueeze(-1)).pow(2)).sum(dim=-1) * turn_has_any_f


        if use_rel:
            tau_safe = torch.where(avail_turns, tau_stack.clamp(min=1e-6), torch.ones_like(tau_stack))
            g_rel = torch.sqrt(tau_safe / (1.0 + tau_safe)) * avail_f
        else:
            g_rel = avail_f

        if (
            eff_use_synergy
            and self.syn_proj is not None
            and self.syn_out is not None
            and self.syn_drop is not None
            and M_eff >= 2
        ):
            h_act = torch.tanh(h_stack)
            proj_list = [
                g_rel[:, :, i].unsqueeze(-1) * torch.tanh(self.syn_proj[eff_mods[i]](h_act[..., i]))
                for i in range(M_eff)
            ]
            pair_sum = torch.zeros((B, L, self.d_lat), device=device, dtype=dtype)
            pair_cnt = torch.zeros((B, L), device=device, dtype=dtype)
            for i in range(M_eff):
                for j in range(i + 1, M_eff):
                    pair_ok = (avail_turns[:, :, i] & avail_turns[:, :, j]).to(dtype)
                    pair_sum = pair_sum + (proj_list[i] * proj_list[j]) * pair_ok.unsqueeze(-1)
                    pair_cnt = pair_cnt + pair_ok

            pair_avg = (pair_sum / pair_cnt.clamp(min=1.0).unsqueeze(-1)) * (pair_cnt >= 1.0).to(dtype).unsqueeze(-1)
            pair_scaled = pair_avg / math.sqrt(float(self.d_lat))
            delta_syn = self.syn_out(self.syn_drop(pair_scaled)).squeeze(-1) * turn_has_any_f
        else:
            delta_syn = torch.zeros_like(mu_cons)

        s_joint = (mu_cons + delta_syn) * turn_has_any_f

        return {
            "w_opt": w_opt,
            "g_rel": g_rel,
            "mu_cons": mu_cons,
            "delta_syn": delta_syn,
            "s_joint": s_joint,
            "var_alea_turn": var_alea_turn,
            "var_epi_turn": var_epi_turn,
            "R_eff": R_eff,
            "turn_has_any": turn_has_any,
        }


class VarianceMatchedOrdinalHead(nn.Module):


    LOGISTIC_SCALE = math.pi / math.sqrt(3.0)

    def __init__(
        self,
        d_lat: int = 16,
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
    ):
        super().__init__()
        self.d_lat = int(d_lat)
        self.task_type = str(task_type).strip().lower()
        if self.task_type not in ("regression", "binary"):
            raise ValueError(f"Unsupported task_type={task_type!r}; expected 'regression' or 'binary'.")

        if self.task_type == "binary":
            self.y_min = 0.0
            self.y_max = 1.0
            self.num_thresholds = 1 if num_thresholds is None else int(num_thresholds)
        else:
            self.y_min = float(y_min)
            self.y_max = float(y_max)
            self.num_thresholds = 24 if num_thresholds is None else int(num_thresholds)

        self.delta_tau = (self.y_max - self.y_min) / float(max(self.num_thresholds, 1))
        taus = torch.tensor(
            [self.y_min + (k + 0.5) * self.delta_tau for k in range(self.num_thresholds)],
            dtype=torch.float32,
        )
        self.register_buffer("taus", taus)
        init_tau_tilde = (
            torch.zeros(self.num_thresholds, dtype=torch.float32)
            if (self.task_type == "binary" or self.num_thresholds == 1)
            else taus.clone()
        )
        self.register_buffer("tau_tilde", init_tau_tilde)
        self.register_buffer("y_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(1.0, dtype=torch.float32))

        y_grid = torch.tensor(
            [self.y_min + k * self.delta_tau for k in range(self.num_thresholds + 1)],
            dtype=torch.float32,
        )
        self.register_buffer("y_grid", y_grid)

        c0 = math.log(math.e - 1.0)
        self.theta_loc = nn.Parameter(torch.tensor(c0, dtype=torch.float32), requires_grad=False)
        self.bias_global = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def get_gamma_loc(self) -> torch.Tensor:
        return torch.ones_like(self.theta_loc)

    def get_delta_tau_tilde(self) -> torch.Tensor:
        return (self.y_max - self.y_min) / (
            float(max(self.num_thresholds, 1)) * self.y_std.clamp(min=1e-5)
        )

    def get_var_res(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.task_type == "binary" or self.num_thresholds == 1:
            return torch.tensor(1e-4, device=device, dtype=dtype)
        dtt = self.get_delta_tau_tilde().to(device=device, dtype=dtype)
        return dtt.pow(2) / 12.0

    def compute_sigma_total(
        self,
        var_alea: torch.Tensor,
        var_epi: torch.Tensor,
        use_rel: bool = True,
        has_any_sub: Optional[torch.Tensor] = None,
        use_rcf: Optional[bool] = None,
    ) -> torch.Tensor:
        eff_rel = bool(use_rcf) if use_rcf is not None else bool(use_rel)
        device = var_alea.device
        dtype = var_alea.dtype
        var_res = self.get_var_res(device=device, dtype=dtype)
        if eff_rel:
            v_a = var_alea.clamp(min=0.0)
            var_post_alea = v_a / (1.0 + v_a)
            if has_any_sub is not None:
                var_post_alea = torch.where(has_any_sub.bool(), var_post_alea, torch.ones_like(var_post_alea))
            total_var = (var_post_alea + var_epi.clamp(min=0.0)) + var_res
            return torch.sqrt(total_var.clamp(min=1e-8))
        return torch.sqrt(torch.ones_like(var_alea) + var_res)

    @torch.no_grad()
    def set_target_stats(self, y_mean: float, y_std: float) -> None:

        sd = max(float(y_std), 1e-5)
        self.y_mean.fill_(float(y_mean))
        self.y_std.fill_(sd)
        if self.task_type == "binary" or self.num_thresholds == 1:
            self.tau_tilde.zero_()
        else:
            self.tau_tilde.copy_((self.taus - float(y_mean)) / sd)

    def get_tau_tilde(self) -> torch.Tensor:

        return self.tau_tilde

    @staticmethod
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

    def forward_score(
        self,
        f: torch.Tensor,
        sigma_total: Optional[torch.Tensor] = None,
    ) -> dict:
        device = f.device
        dtype = f.dtype
        gamma_loc = self.get_gamma_loc().to(device=device, dtype=dtype)
        tau_t = self.get_tau_tilde().to(device=device, dtype=dtype)
        bg = self.bias_global.to(device=device, dtype=dtype)

        if sigma_total is None:
            var_res = self.get_var_res(device=device, dtype=dtype)
            sig = torch.sqrt(torch.ones_like(f) + var_res)
        else:
            sig = sigma_total.to(device=device, dtype=dtype).clamp(min=1e-6)

        logits = self.LOGISTIC_SCALE * (gamma_loc * f.unsqueeze(-1) + bg - tau_t.unsqueeze(0)) / sig.unsqueeze(-1)
        probs = torch.sigmoid(logits)

        if self.task_type == "binary" or self.num_thresholds == 1:
            y_hat = probs.squeeze(-1)
            return {
                "y_hat": y_hat,
                "probs": probs,
                "logits": logits,
                "y_std_pred": sig,
                "q05": y_hat,
                "q95": y_hat,
            }

        y_hat = self.y_min + self.delta_tau * probs.sum(dim=-1)
        q_0 = (1.0 - probs[:, :1]).clamp(min=0.0)
        q_mid = (probs[:, :-1] - probs[:, 1:]).clamp(min=0.0)
        q_K = probs[:, -1:].clamp(min=0.0)
        q_raw = torch.cat([q_0, q_mid, q_K], dim=-1)
        q = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        y_grid = self.y_grid.to(device=device, dtype=dtype)
        y_std_pred = torch.sqrt(
            (q * (y_grid.unsqueeze(0) - y_hat.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=0.0) + 1e-8
        )

        cdf = torch.cumsum(q, dim=-1)
        q05_raw = self._interp_quantile(cdf, y_grid, 0.05)
        q95_raw = self._interp_quantile(cdf, y_grid, 0.95)
        q05 = torch.minimum(q05_raw, y_hat).clamp(min=self.y_min, max=self.y_max)
        q95 = torch.maximum(q95_raw, y_hat).clamp(min=self.y_min, max=self.y_max)

        return {
            "y_hat": y_hat,
            "probs": probs,
            "logits": logits,
            "y_std_pred": y_std_pred,
            "q05": q05,
            "q95": q95,
        }


CANONICAL_ABLATIONS: Tuple[str, ...] = (
    "none",
    "no_upool",
    "no_corr",
    "no_rel",
    "no_synergy",
    "plus_synergy",
)
ABLATION_ALIASES: Dict[str, str] = {
    "no_tmre": "no_upool",
    "no_mte": "no_upool",
    "no_rcf": "no_rel",
    "no_jsc": "no_synergy",
    "no_struct": "no_synergy",
}


def normalize_ablation(ablation: str) -> str:

    ablation_raw = str(ablation).strip().lower()
    ablation_norm = ABLATION_ALIASES.get(ablation_raw, ablation_raw)
    if ablation_norm not in CANONICAL_ABLATIONS:
        raise ValueError(
            f"Unsupported ablation={ablation!r}; expected one of {CANONICAL_ABLATIONS} "
            f"(or legacy aliases {tuple(ABLATION_ALIASES.keys())})."
        )
    return ablation_norm


class CPDMLNet(nn.Module):


    def __init__(
        self,
        dims: Dict[str, int],
        d_lat: int = 16,
        feat_dropout: float = 0.45,
        modality_dropout: float = 0.15,
        task_type: str = "regression",
        y_min: float = 0.0,
        y_max: float = 24.0,
        num_thresholds: Optional[int] = None,
        cvar_alpha: float = 0.75,
        ablation: str = "none",
        use_synergy: bool = False,
    ):
        super().__init__()
        if not dims:
            raise ValueError("`dims` must contain at least one modality.")

        ablation_norm = normalize_ablation(ablation)
        if ablation_norm == "no_synergy":
            eff_use_synergy = False
        elif ablation_norm == "plus_synergy":
            eff_use_synergy = True
        else:
            eff_use_synergy = bool(use_synergy)

        self.modalities = tuple(dims.keys())
        self.dims = {m: int(dims[m]) for m in self.modalities}
        self.d_lat = int(d_lat)
        self.feat_dropout = float(feat_dropout)
        self.modality_dropout = float(modality_dropout)
        self.task_type = str(task_type).strip().lower()
        self.y_min = 0.0 if self.task_type == "binary" else float(y_min)
        self.y_max = 1.0 if self.task_type == "binary" else float(y_max)
        self.cvar_alpha = float(cvar_alpha)
        self.ablation = ablation_norm
        self.use_synergy = eff_use_synergy

        self.register_buffer("y_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("y_std", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer(
            "oos_prior",
            torch.full((len(self.modalities),), 1.0 / float(len(self.modalities)), dtype=torch.float32),
        )


        self.encoders = nn.ModuleDict({
            m: GaussianEvidenceEncoder(
                in_dim=self.dims[m],
                d_lat=self.d_lat,
                feat_dropout=self.feat_dropout,
            )
            for m in self.modalities
        })


        self.cpsf = TurnCorrelatedPrecisionSynergyFusion(
            self.modalities,
            d_lat=self.d_lat,
            lat_dropout=self.feat_dropout,
            use_synergy=self.use_synergy,
        )


        self.ordinal_head = VarianceMatchedOrdinalHead(
            d_lat=self.d_lat,
            task_type=self.task_type,
            y_min=self.y_min,
            y_max=self.y_max,
            num_thresholds=num_thresholds,
        )
        self.use_tp_ker: bool = False

    @torch.no_grad()
    def configure_tp_kernel(self, tp_dict: dict) -> None:

        dev = self.oos_prior.device
        dt = self.oos_prior.dtype
        cc = tp_dict["centers_cat"].detach().to(device=dev, dtype=dt).contiguous()
        self.register_buffer("tp_centers", cc)
        self.register_buffer("tp_c2", cc.pow(2).sum(dim=1, keepdim=True).T)
        self.register_buffer("tp_gamma", torch.tensor(float(tp_dict["gamma"]), device=dev, dtype=dt))
        self.register_buffer("tp_dual_w", tp_dict["dual_w"].detach().to(device=dev, dtype=dt).contiguous().view(-1))
        self.register_buffer("tp_bias", torch.tensor(float(tp_dict["bias"]), device=dev, dtype=dt))
        self.register_buffer("tp_res_loo", tp_dict["res_loo"].detach().to(device=dev, dtype=dt).contiguous().view(-1))
        w_ref = [float(tp_dict["f_indep_weights"][m]) for m in self.modalities]
        self.register_buffer("tp_w_ref", torch.tensor(w_ref, device=dev, dtype=dt))
        if not hasattr(self, "tp_gate"):
            self.tp_gate = nn.Parameter(torch.tensor(1.0, device=dev, dtype=dt))
        else:
            self.tp_gate.data.fill_(1.0)
        self.use_tp_ker = True

    def set_target_stats(self, mean: float, std: float) -> None:
        with torch.no_grad():
            self.y_mean.fill_(float(mean))
            self.y_std.fill_(max(float(std), 1e-5))
        self.ordinal_head.set_target_stats(mean, std)

    def set_oos_prior(self, prior_dict: Dict[str, float]) -> None:
        M = len(self.modalities)
        vals = [
            max(float(prior_dict.get(m, 1.0 / float(M))), 0.0)
            for m in self.modalities
        ]
        t = torch.tensor(vals, dtype=self.oos_prior.dtype, device=self.oos_prior.device)
        t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        t_sum = t.sum()
        if float(t_sum.item()) <= 0.0:
            t = torch.full((M,), 1.0 / float(M), dtype=self.oos_prior.dtype, device=self.oos_prior.device)
        else:
            t = t / t_sum
        with torch.no_grad():
            self.oos_prior.copy_(t)

    def set_fusion_priors(
        self,
        tau0_dict: Optional[Dict[str, float]] = None,
        err_corr: Optional[torch.Tensor] = None,
    ) -> None:

        if tau0_dict is not None:
            for m in self.modalities:
                if m in tau0_dict:
                    self.encoders[m].set_prior(tau0_dict[m])
            self.set_oos_prior(tau0_dict)
        self.cpsf.set_priors(err_corr=err_corr, tau0_dict=tau0_dict)

    @torch.no_grad()
    def load_init_bases(
        self,
        fold_stats: Dict[str, dict],
        allow_rbf: bool = True,
        allow_tp: bool = True,
    ) -> Dict[str, bool]:
        loaded = {}
        for m in self.modalities:
            m_stats = fold_stats.get(m, {}) if isinstance(fold_stats, dict) else {}
            v_top = m_stats.get("init_basis", None) if isinstance(m_stats, dict) else None
            w_ridge = m_stats.get("w_ridge_anchor", None) if isinstance(m_stats, dict) else None
            loaded[m] = self.encoders[m].load_init_basis(v_top, w_ridge=w_ridge)
            if allow_rbf and isinstance(m_stats, dict) and m_stats.get("use_rbf", False):
                self.encoders[m].configure_rbf_anchor(
                    centers=m_stats["rbf_centers"],
                    gamma=float(m_stats["rbf_gamma"]),
                    dual_w=m_stats["rbf_dual_anchor"],
                    bias=float(m_stats["rbf_bias_anchor"]),
                    loo_preds=m_stats.get("rbf_loo_preds", None),
                )
        tp_d = fold_stats.get("tp_ker", None) if isinstance(fold_stats, dict) else None
        if allow_rbf and allow_tp and isinstance(tp_d, dict) and tp_d.get("use_tp", False):
            self.configure_tp_kernel(tp_d)
        return loaded

    def get_optimizer_param_groups(
        self,
        base_lr: float,
        weight_decay: float,
    ) -> List[dict]:

        param_groups: List[dict] = []
        handled_ids = set()
        d_ref = float(self.d_lat)

        for m in self.modalities:
            enc = self.encoders[m]
            scale_m = math.sqrt(d_ref / float(max(self.dims[m], 1)))


            in_params: List[nn.Parameter] = []
            for p in (enc.raw_proj.weight, enc.rkhs_risk.weight):
                if p.requires_grad and id(p) not in handled_ids:
                    in_params.append(p)
                    handled_ids.add(id(p))
            if in_params:
                param_groups.append({
                    "params": in_params,
                    "lr": float(base_lr) * scale_m,
                    "weight_decay": 0.0,
                    "name": f"ntk_in_{m}",
                })


            nl_params: List[nn.Parameter] = []
            p_nl = enc.nonlin_in.weight
            if p_nl.requires_grad and id(p_nl) not in handled_ids:
                nl_params.append(p_nl)
                handled_ids.add(id(p_nl))
            if nl_params:
                param_groups.append({
                    "params": nl_params,
                    "lr": float(base_lr) * scale_m,
                    "weight_decay": float(weight_decay),
                    "name": f"ntk_nonlin_{m}",
                })


        decay_params: List[nn.Parameter] = []
        for m in self.modalities:
            enc = self.encoders[m]
            for p in (enc.nonlin_out.weight, enc.risk_nonlin.weight, enc.tau_net.weight):
                if p.requires_grad and id(p) not in handled_ids:
                    decay_params.append(p)
                    handled_ids.add(id(p))

        if self.cpsf.syn_proj is not None:
            for proj_layer in self.cpsf.syn_proj.values():
                p = proj_layer.weight
                if p.requires_grad and id(p) not in handled_ids:
                    decay_params.append(p)
                    handled_ids.add(id(p))

        if self.cpsf.syn_out is not None:
            p = self.cpsf.syn_out.weight
            if p.requires_grad and id(p) not in handled_ids:
                decay_params.append(p)
                handled_ids.add(id(p))

        if self.cpsf.delta_L.requires_grad and id(self.cpsf.delta_L) not in handled_ids:
            decay_params.append(self.cpsf.delta_L)
            handled_ids.add(id(self.cpsf.delta_L))


        no_decay_params: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad or id(param) in handled_ids:
                continue
            if (
                param.ndim <= 1
                or name.endswith(".bias")
                or "lat_norm" in name
                or "nonlin_norm" in name
                or "temp_norm" in name
                or "theta_" in name
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
            handled_ids.add(id(param))

        if decay_params:
            param_groups.append({
                "params": decay_params,
                "lr": float(base_lr),
                "weight_decay": float(weight_decay),
                "name": "decay",
            })
        if no_decay_params:
            param_groups.append({
                "params": no_decay_params,
                "lr": float(base_lr),
                "weight_decay": 0.0,
                "name": "no_decay",
            })

        return param_groups

    def structural_prox_loss(self, eff_mods: Optional[List[str]] = None, dl_scale: float = 1.0) -> torch.Tensor:
        _ = eff_mods
        l_s = self.cpsf.structural_prox_loss(
            use_corr=(self.ablation not in ("no_corr", "no_rel")),
            use_synergy=self.use_synergy,
            dl_scale=dl_scale,
        )
        if self.use_tp_ker and hasattr(self, "tp_gate"):
            l_s = l_s + (self.tp_gate - 1.0).pow(2)
        return l_s

    def forward(
        self,
        batch: dict,
        active_mods: Optional[Tuple[str, ...]] = None,
        modality_dropout: Optional[float] = None,
        eval_mod_mask: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, dict]:
        turn_mask = (batch["turn_mask"] if "turn_mask" in batch else batch["mask"]).bool()
        if active_mods is None:
            eff_mods = [m for m in self.modalities if m in batch]
        else:
            eff_mods = [m for m in active_mods if m in self.encoders]
        if not eff_mods:
            raise ValueError(f"No valid active modalities found in {active_mods or self.modalities}.")

        use_upool = self.ablation != "no_upool"
        use_rel = self.ablation != "no_rel"
        use_corr = self.ablation != "no_corr"
        use_synergy = self.use_synergy
        mod_drop = self.modality_dropout if modality_dropout is None else float(modality_dropout)

        s_turns_mods: Dict[str, torch.Tensor] = {}
        h_turns_mods: Dict[str, torch.Tensor] = {}
        tau_turns_mods: Dict[str, torch.Tensor] = {}
        tau_scale_mods: Dict[str, torch.Tensor] = {}
        valid_mods: Dict[str, torch.Tensor] = {}
        eff_mask_mods: Dict[str, torch.Tensor] = {}

        if eval_mod_mask is not None and isinstance(eval_mod_mask, torch.Tensor):
            mm_tensor = eval_mod_mask.to(device=turn_mask.device).bool()
            if mm_tensor.dim() == 2:
                if mm_tensor.size(1) != len(eff_mods):
                    raise ValueError(
                        f"eval_mod_mask dim=1 ({mm_tensor.size(1)}) must equal len(eff_mods) ({len(eff_mods)})."
                    )
            elif mm_tensor.dim() == 3:
                if mm_tensor.size(2) != len(eff_mods):
                    raise ValueError(
                        f"eval_mod_mask dim=2 ({mm_tensor.size(2)}) must equal len(eff_mods) ({len(eff_mods)})."
                    )
            else:
                raise ValueError(
                    f"eval_mod_mask Tensor must have shape [B, M] or [B, L, M], got {tuple(mm_tensor.shape)}."
                )
        elif eval_mod_mask is not None and not isinstance(eval_mod_mask, dict):
            raise TypeError(
                f"eval_mod_mask must be Tensor, Dict[str, Tensor], or None; got {type(eval_mod_mask).__name__}."
            )
        else:
            mm_tensor = None

        sample_idx = batch.get("sample_idx", None)
        for idx_m, m in enumerate(eff_mods):
            mod_valid = batch.get(f"{m}_valid", None)
            eff_mask = (turn_mask & mod_valid.bool()) if mod_valid is not None else turn_mask
            if mm_tensor is not None:
                if mm_tensor.dim() == 2:
                    eff_mask = eff_mask & mm_tensor[:, idx_m].unsqueeze(1)
                else:
                    eff_mask = eff_mask & mm_tensor[:, :, idx_m]
            elif isinstance(eval_mod_mask, dict):
                if m in eval_mod_mask and eval_mod_mask[m] is not None:
                    mm_m = eval_mod_mask[m].to(device=turn_mask.device).bool()
                    if mm_m.dim() == 1:
                        eff_mask = eff_mask & mm_m.unsqueeze(1)
                    elif mm_m.dim() == 2:
                        eff_mask = eff_mask & mm_m
                    else:
                        raise ValueError(
                            f"eval_mod_mask[{m!r}] Tensor must have shape [B] or [B, L], got {tuple(mm_m.shape)}."
                        )
            s_t, h_t, tau_t, tau_scale_t, hv_m = self.encoders[m](batch[m], eff_mask, sample_idx=sample_idx)
            s_turns_mods[m] = s_t
            h_turns_mods[m] = h_t
            tau_turns_mods[m] = tau_t
            tau_scale_mods[m] = tau_scale_t
            valid_mods[m] = hv_m
            eff_mask_mods[m] = eff_mask

        B, L = turn_mask.shape
        device = turn_mask.device
        dtype = s_turns_mods[eff_mods[0]].dtype
        M = len(eff_mods)

        s_stack = torch.stack([s_turns_mods[m] for m in eff_mods], dim=-1)
        h_stack = torch.stack([h_turns_mods[m] for m in eff_mods], dim=-1)
        tau_stack = torch.stack([tau_turns_mods[m] for m in eff_mods], dim=-1)
        avail_turns = torch.stack([eff_mask_mods[m] for m in eff_mods], dim=-1)
        global_avail = avail_turns.any(dim=1)

        if self.training and M > 1 and mod_drop > 0.0:
            num_valid_global = global_avail.sum(dim=1)
            trigger = (num_valid_global >= 2) & (torch.rand(B, device=device) < mod_drop)
            if trigger.any():
                rand_scores = torch.rand(B, M, device=device, dtype=torch.float32)
                rand_scores = rand_scores.masked_fill(~global_avail, -1.0)
                drop_idx = rand_scores.argmax(dim=1)
                drop_mask = torch.zeros(B, M, device=device, dtype=torch.bool)
                b_idx = torch.arange(B, device=device)[trigger]
                drop_mask[b_idx, drop_idx[trigger]] = True
                avail_turns = avail_turns & (~drop_mask.unsqueeze(1))

        avail_f = avail_turns.to(dtype)
        s_stack_in = s_stack * avail_f
        h_stack_in = h_stack * avail_turns.unsqueeze(2).to(dtype)
        tau_stack_in = tau_stack * avail_f
        avail_sub = avail_turns.any(dim=1)

        mod_indices = [self.modalities.index(m) for m in eff_mods]
        prior_raw = self.oos_prior[mod_indices].to(device=device, dtype=dtype).clamp(min=0.0)
        prior_sum = prior_raw.sum()
        if float(prior_sum.detach().item()) > 1e-8:
            prior_eff = prior_raw / prior_sum
        else:
            prior_eff = torch.full((M,), 1.0 / float(M), device=device, dtype=dtype)
        oos_prior_map = {m: float(prior_eff[i].detach().item()) for i, m in enumerate(eff_mods)}


        cpsf_out = self.cpsf(
            s_stack=s_stack_in,
            h_stack=h_stack_in,
            tau_stack=tau_stack_in,
            avail_turns=avail_turns,
            eff_mods=eff_mods,
            mod_indices=mod_indices,
            use_rel=use_rel,
            use_corr=use_corr,
            use_synergy=use_synergy,
        )
        mu_cons = cpsf_out["mu_cons"]
        delta_syn = cpsf_out["delta_syn"]
        s_joint = cpsf_out["s_joint"]
        v_alea_t = cpsf_out["var_alea_turn"]
        v_epi_t = cpsf_out["var_epi_turn"]
        R_eff = cpsf_out["R_eff"]
        turn_has_any = cpsf_out["turn_has_any"]
        turn_has_any_f = turn_has_any.to(dtype)


        if use_rel:
            is_terms: List[torch.Tensor] = []
            for m in eff_mods:
                eff_m = eff_mask_mods[m]
                if eff_m.any():
                    r_m = tau_scale_mods[m][eff_m].clamp(min=1e-4)
                    is_div = 0.5 * (r_m - torch.log(r_m) - 1.0)
                    is_terms.append(is_div.mean())
            if is_terms:
                kl_prec = torch.stack(is_terms).mean()
            else:
                kl_prec = torch.zeros((), device=device, dtype=dtype)
        else:
            kl_prec = torch.zeros((), device=device, dtype=dtype)


        if use_upool:
            v_alea_pos = v_alea_t.clamp(min=0.0)
            turn_var_eff = v_alea_pos / (1.0 + v_alea_pos) + v_epi_t.clamp(min=0.0) + 1e-2
            turn_prec = (1.0 / turn_var_eff) * turn_has_any_f
            alpha_turn = turn_prec / turn_prec.sum(dim=1, keepdim=True).clamp(min=1e-8)
        else:
            alpha_turn = turn_has_any_f / turn_has_any_f.sum(dim=1, keepdim=True).clamp(min=1.0)

        has_any_sub = turn_has_any.any(dim=-1)
        has_any_f = has_any_sub.to(dtype)
        f_full = (alpha_turn * s_joint).sum(dim=1) * has_any_f
        var_alea = (alpha_turn * v_alea_t).sum(dim=1) * has_any_f
        var_epi = (alpha_turn * v_epi_t).sum(dim=1) * has_any_f
        w_sub = (alpha_turn.unsqueeze(-1) * cpsf_out["w_opt"]).sum(dim=1) * has_any_f.unsqueeze(-1)
        g_norm = cpsf_out["g_rel"] / cpsf_out["g_rel"].sum(dim=-1, keepdim=True).clamp(min=1e-8)
        w_sub_lat = (alpha_turn.unsqueeze(-1) * g_norm).sum(dim=1) * has_any_f.unsqueeze(-1)
        syn_ratio_t = delta_syn.abs() / (mu_cons.abs() + delta_syn.abs() + 1e-8)
        syn_ratio = (alpha_turn * syn_ratio_t).sum(dim=1) * has_any_f
        delta_syn_abs = (alpha_turn * delta_syn.abs()).sum(dim=1) * has_any_f


        if (
            self.use_tp_ker
            and len(eff_mods) == len(self.modalities)
            and tuple(eff_mods) == tuple(self.modalities)
            and all(self.encoders[m].use_rbf for m in eff_mods)
        ):
            all_ok = avail_sub.all(dim=-1)
            if all_ok.any():
                if (
                    self.training
                    and sample_idx is not None
                    and self.tp_res_loo.numel() > 0
                    and bool((sample_idx >= 0).all().item())
                    and bool((sample_idx < self.tp_res_loo.numel()).all().item())
                ):
                    delta_tp = self.tp_res_loo[sample_idx.long().to(self.tp_res_loo.device)].to(device, dtype)
                else:
                    xb_list: List[torch.Tensor] = []
                    s0_list: List[torch.Tensor] = []
                    for i_m, m in enumerate(eff_mods):
                        enc_m = self.encoders[m]
                        mv_m = avail_turns[:, :, i_m]
                        xc_m = torch.where(mv_m.unsqueeze(-1), batch[m], torch.zeros_like(batch[m]))
                        cnt_m = mv_m.to(dtype).sum(dim=1, keepdim=True).clamp(min=1.0)
                        hv_all = mv_m.any(dim=-1).to(dtype)
                        xb_list.append((xc_m.sum(dim=1) / cnt_m) * hv_all.unsqueeze(-1))
                        s0_list.append(enc_m.eval_rbf_subject_anchor(xc_m, mv_m))
                    x_cat = torch.cat(xb_list, dim=1)
                    a2_c = x_cat.pow(2).sum(dim=1, keepdim=True)
                    d2_c = (a2_c + self.tp_c2 - 2.0 * (x_cat @ self.tp_centers.T)).clamp(min=0.0)
                    f_tp = torch.exp(-self.tp_gamma * d2_c) @ self.tp_dual_w + self.tp_bias
                    f_add0 = sum(self.tp_w_ref[i_m] * s0_list[i_m] for i_m in range(len(eff_mods)))
                    delta_tp = f_tp - f_add0
                gate_tp = torch.clamp(self.tp_gate, 0.0, 1.5)
                f_full = f_full + gate_tp * delta_tp * all_ok.to(dtype)
                delta_syn_abs = delta_syn_abs + (gate_tp * delta_tp).abs() * all_ok.to(dtype)


        sigma_total = self.ordinal_head.compute_sigma_total(
            var_alea,
            var_epi,
            use_rel=use_rel,
            has_any_sub=has_any_sub,
        )
        out_full = self.ordinal_head.forward_score(f_full, sigma_total=sigma_total)
        pred_raw = out_full["y_hat"]
        probs_full = out_full["probs"]
        logits_full = out_full["logits"]
        y_std_pred = out_full["y_std_pred"]
        q05 = out_full["q05"]
        q95 = out_full["q95"]

        if self.task_type == "regression":
            pred_for_ccc = self.ordinal_head.forward_score(f_full, sigma_total=sigma_total.detach())["y_hat"]
        else:
            pred_for_ccc = pred_raw


        uni_preds: Dict[str, torch.Tensor] = {}
        uni_pred_for_ccc: Dict[str, torch.Tensor] = {}
        uni_probs: Dict[str, torch.Tensor] = {}
        uni_logits: Dict[str, torch.Tensor] = {}
        for m in eff_mods:
            eff_mask_m = eff_mask_mods[m]
            eff_m_f = eff_mask_m.to(dtype)
            hv_m = valid_mods[m]
            hv_m_f = hv_m.to(dtype)
            s_m = s_turns_mods[m]
            tau_m = tau_turns_mods[m]

            if use_rel:
                v_m_t = (1.0 / tau_m.clamp(min=1e-4)) * eff_m_f
            else:
                v_m_t = eff_m_f

            if use_upool:
                turn_var_m = v_m_t / (1.0 + v_m_t) + 1e-2
                turn_prec_m = (1.0 / turn_var_m) * eff_m_f
                alpha_m = turn_prec_m / turn_prec_m.sum(dim=1, keepdim=True).clamp(min=1e-8)
            else:
                alpha_m = eff_m_f / eff_m_f.sum(dim=1, keepdim=True).clamp(min=1.0)

            s_m_base = (alpha_m * s_m).sum(dim=1) * hv_m_f
            var_alea_m = (alpha_m * v_m_t).sum(dim=1) * hv_m_f
            sigma_m = self.ordinal_head.compute_sigma_total(
                var_alea_m,
                torch.zeros_like(var_alea_m),
                use_rel=use_rel,
                has_any_sub=hv_m,
            )

            out_m = self.ordinal_head.forward_score(s_m_base, sigma_total=sigma_m)
            uni_preds[m] = out_m["y_hat"]
            uni_probs[m] = out_m["probs"]
            uni_logits[m] = out_m["logits"]
            if self.task_type == "regression":
                uni_pred_for_ccc[m] = self.ordinal_head.forward_score(s_m_base, sigma_total=sigma_m.detach())["y_hat"]
            else:
                uni_pred_for_ccc[m] = out_m["y_hat"]

        w_means: Dict[str, float] = {m: 0.0 for m in self.modalities}
        for idx, m in enumerate(eff_mods):
            w_m = w_sub[:, idx]
            w_means[m] = float(w_m.mean().detach().item()) if w_m.numel() > 0 else 0.0

        aux = {
            "pred": pred_raw,
            "pred_for_ccc": pred_for_ccc,
            "probs": probs_full,
            "logits": logits_full,
            "y_std_pred": y_std_pred,
            "q05": q05,
            "q95": q95,
            "f_full": f_full,
            "var_alea": var_alea,
            "var_epi": var_epi,
            "var_disagree": var_epi,
            "sigma_total": sigma_total,
            "kl_prec": kl_prec,
            "w_sub": w_sub,
            "w_sub_lat": w_sub_lat,
            "syn_ratio": syn_ratio,
            "w_means": w_means,
            "alpha_turn": alpha_turn,
            "delta_syn": delta_syn,
            "delta_syn_abs": delta_syn_abs,
            "s_joint": s_joint,
            "eff_mods": eff_mods,
            "valid_mods": valid_mods,
            "avail_sub": avail_sub,
            "avail_turns": avail_turns,
            "mu_mods": uni_preds,
            "uni_pred_for_ccc": uni_pred_for_ccc,
            "uni_probs": uni_probs,
            "uni_logits": uni_logits,
            "oos_prior_map": oos_prior_map,
            "err_corr_learned": R_eff,
        }
        return pred_raw, aux


class CohortMemoryCCC(nn.Module):


    def __init__(self, num_samples: int = 0, eps: float = 1e-8):
        super().__init__()
        self.eps = float(eps)
        n = max(int(num_samples), 0)
        self.register_buffer("pred_bank", torch.zeros(n, dtype=torch.float32))
        self.register_buffer("target_bank", torch.zeros(n, dtype=torch.float32))
        self.register_buffer("visited", torch.zeros(n, dtype=torch.bool))

    @torch.no_grad()
    def reset(self, num_samples: int, targets: Optional[torch.Tensor] = None) -> None:
        n = max(int(num_samples), 0)
        device = self.pred_bank.device
        self.pred_bank = torch.zeros(n, dtype=torch.float32, device=device)
        if targets is not None and targets.numel() == n:
            self.target_bank = targets.detach().float().view(-1).to(device)
        else:
            self.target_bank = torch.zeros(n, dtype=torch.float32, device=device)
        self.visited = torch.zeros(n, dtype=torch.bool, device=device)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        sample_idx: Optional[torch.Tensor] = None,
        update_bank: bool = True,
    ) -> torch.Tensor:
        p_b = pred.view(-1).float()
        t_b = target.view(-1).float()
        n_bank = int(self.pred_bank.numel())

        use_bank = (
            sample_idx is not None
            and n_bank >= 4
            and sample_idx.numel() == p_b.numel()
            and bool((sample_idx >= 0).all().item())
            and bool((sample_idx < n_bank).all().item())
        )
        if not use_bank:
            return (1.0 - batch_ccc(p_b, t_b, eps=self.eps)).to(pred.dtype)

        idx = sample_idx.long().to(device=p_b.device).view(-1)
        cohort_pred = self.pred_bank.detach().to(device=p_b.device, dtype=torch.float32).clone()
        cohort_target = self.target_bank.detach().to(device=p_b.device, dtype=torch.float32).clone()
        cohort_pred[idx] = p_b
        cohort_target[idx] = t_b

        active = self.visited.to(device=p_b.device).clone()
        active[idx] = True

        n_act = int(active.sum().item())
        if n_act < 4:
            loss_ccc = p_b.new_tensor(0.0)
        else:
            p_act = cohort_pred[active]
            t_act = cohort_target[active]
            t_mean = t_act.mean()
            t_var = ((t_act - t_mean) ** 2).mean()
            if float(t_var.detach().item()) < 1e-6:
                loss_ccc = p_b.new_tensor(0.0)
            else:
                p_mean = p_act.mean()
                p_var = ((p_act - p_mean) ** 2).mean()
                cov = ((p_act - p_mean) * (t_act - t_mean)).mean()
                ccc = (2.0 * cov) / (p_var + t_var + (p_mean - t_mean) ** 2 + self.eps)
                loss_ccc = 1.0 - ccc

        if update_bank:
            with torch.no_grad():
                idx_bank = idx.to(device=self.pred_bank.device)
                self.pred_bank[idx_bank] = p_b.detach().to(device=self.pred_bank.device, dtype=torch.float32)
                self.target_bank[idx_bank] = t_b.detach().to(device=self.target_bank.device, dtype=torch.float32)
                self.visited[idx_bank] = True

        return loss_ccc.to(pred.dtype)


class CPDMLLoss(nn.Module):


    def __init__(
        self,
        uni_weight: float = 0.1,
        prox_weight: float = 0.1,
        task_type: str = "regression",
        ccc_weight: float = 0.0,
        is_scale: float = 3.0,
        dl_scale: float = 3.0,
    ):
        super().__init__()
        self.uni_weight = float(uni_weight)
        self.prox_weight = float(prox_weight)
        self.task_type = str(task_type).strip().lower()
        self.ccc_weight = float(ccc_weight)
        self.is_scale = float(is_scale)
        self.dl_scale = float(dl_scale)

        self.cohort_ccc = CohortMemoryCCC()

        if self.task_type == "binary":
            init_taus = torch.tensor([0.5], dtype=torch.float32)
        else:
            init_taus = torch.arange(0.5, 24.0, 1.0, dtype=torch.float32)
        self.register_buffer("ord_taus", init_taus)

    @torch.no_grad()
    def set_cohort_reference(
        self,
        train_targets: torch.Tensor,
        taus: Optional[torch.Tensor] = None,
    ) -> None:
        ref = train_targets.detach().float().view(-1).cpu()
        self.cohort_ccc.reset(int(ref.numel()), targets=ref)

        if taus is not None:
            eff_taus = taus.detach().float().view(-1).cpu()
        else:
            eff_taus = self.ord_taus.detach().float().cpu()
        self.ord_taus = eff_taus.to(self.ord_taus.device)

    def _compute_prox_loss(
        self,
        model: Optional[nn.Module],
        eff_mods: List[str],
        device: torch.device,
        dtype: torch.dtype,
        warmup_fusion: bool = False,
        kl_prec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.prox_weight <= 0.0:
            return torch.zeros((), device=device, dtype=dtype)

        l_prox = torch.zeros((), device=device, dtype=dtype)
        if model is not None and hasattr(model, "encoders"):
            prox_terms: List[torch.Tensor] = []
            for m in eff_mods:
                if m in model.encoders:
                    prox_terms.append(model.encoders[m].proximal_subspace_loss())

            if prox_terms:
                l_prox = l_prox + torch.stack(prox_terms).mean().to(device=device, dtype=dtype)

            if (not warmup_fusion) and hasattr(model, "structural_prox_loss"):
                l_prox = l_prox + model.structural_prox_loss(eff_mods, dl_scale=self.dl_scale).to(device=device, dtype=dtype)

        if kl_prec is not None and torch.is_tensor(kl_prec):
            l_prox = l_prox + self.is_scale * kl_prec.to(device=device, dtype=dtype)

        return l_prox

    def _compute_task_loss(
        self,
        pred: torch.Tensor,
        logits: Optional[torch.Tensor],
        probs: Optional[torch.Tensor],
        target: torch.Tensor,
        taus: torch.Tensor,
        delta_tau_tilde: Union[float, torch.Tensor],
        use_cohort_ccc_bank: bool = False,
        sample_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = probs
        t_k = (target.unsqueeze(-1) >= taus.unsqueeze(0)).to(logits.dtype)
        if self.task_type == "binary":
            l_bce = F.binary_cross_entropy_with_logits(logits, t_k).mean()
            zero = target.new_tensor(0.0)
            return l_bce, zero, zero

        if self.ccc_weight > 0.0:
            if use_cohort_ccc_bank:
                l_ccc = self.cohort_ccc(pred, target, sample_idx=sample_idx, update_bank=True)
            else:
                l_ccc = 1.0 - batch_ccc(pred, target)
        else:
            l_ccc = target.new_tensor(0.0)

        bce_k = F.binary_cross_entropy_with_logits(logits, t_k.to(logits.dtype), reduction="none")
        dtt = (
            delta_tau_tilde.to(device=bce_k.device, dtype=bce_k.dtype)
            if torch.is_tensor(delta_tau_tilde)
            else bce_k.new_tensor(float(delta_tau_tilde))
        )
        l_crps = (0.5 * dtt) * bce_k.sum(dim=-1).mean()
        loss_task = self.ccc_weight * l_ccc + l_crps
        return loss_task, l_ccc, l_crps

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        aux: dict,
        model: Optional[nn.Module] = None,
        sample_idx: Optional[torch.Tensor] = None,
        warmup_fusion: bool = False,
        return_parts: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        target = target.view(-1).float()
        pred_ccc = aux.get("pred_for_ccc", pred).view(-1).float()

        if model is not None and hasattr(model, "ordinal_head"):
            taus = model.ordinal_head.taus.to(device=target.device, dtype=target.dtype)
            delta_tau_tilde = model.ordinal_head.get_delta_tau_tilde()
        else:
            taus = self.ord_taus.to(device=target.device, dtype=target.dtype)
            delta_tau_tilde = 1.0 / float(max(taus.numel(), 1))

        eff_mods = aux["eff_mods"]
        valid_mods = aux.get("valid_mods", {})
        uni_ccc_map = aux.get("uni_pred_for_ccc", aux.get("mu_mods", {}))


        mod_losses: List[torch.Tensor] = []
        mod_weights: List[float] = []
        for idx_m, m in enumerate(eff_mods):
            if m in valid_mods:
                v_mask = valid_mods[m].bool()
            elif "avail_sub" in aux:
                v_mask = aux["avail_sub"][:, idx_m].bool()
            else:
                v_mask = torch.ones_like(target, dtype=torch.bool)
            if not v_mask.any():
                continue

            pred_m_ccc = uni_ccc_map[m].view(-1)[v_mask].float()
            y_v = target[v_mask]
            logits_m = aux["uni_logits"][m][v_mask] if ("uni_logits" in aux and m in aux["uni_logits"]) else None
            probs_m = aux["uni_probs"][m][v_mask] if ("uni_probs" in aux and m in aux["uni_probs"]) else None

            loss_m, _, _ = self._compute_task_loss(
                pred=pred_m_ccc,
                logits=logits_m,
                probs=probs_m,
                target=y_v,
                taus=taus,
                delta_tau_tilde=delta_tau_tilde,
                use_cohort_ccc_bank=False,
                sample_idx=None,
            )
            mod_losses.append(loss_m)

            w_m = 0.0
            if (
                model is not None
                and hasattr(model, "oos_prior")
                and hasattr(model, "modalities")
                and m in model.modalities
            ):
                m_idx = model.modalities.index(m)
                w_m = max(float(model.oos_prior[m_idx].detach().item()), 0.0)
            elif "oos_prior_map" in aux and m in aux["oos_prior_map"]:
                w_m = max(float(aux["oos_prior_map"][m]), 0.0)
            mod_weights.append(w_m)

        uni_loss = target.new_tensor(0.0)
        if mod_losses:
            w_sum = sum(mod_weights)
            if w_sum > 1e-8:
                uni_loss = sum((w / w_sum) * l_m for w, l_m in zip(mod_weights, mod_losses))
            else:
                uni_loss = torch.stack(mod_losses).mean()

        l_prox = self._compute_prox_loss(
            model,
            eff_mods,
            device=target.device,
            dtype=target.dtype,
            warmup_fusion=warmup_fusion,
            kl_prec=aux.get("kl_prec", None),
        )

        if warmup_fusion:
            total_loss = uni_loss + self.prox_weight * l_prox
            if return_parts:
                return total_loss, {
                    "total": float(total_loss.detach().item()),
                    "ccc": 0.0,
                    "crps": 0.0,
                    "uni": float(uni_loss.detach().item()),
                    "prox": float(l_prox.detach().item()),
                }
            return total_loss

        loss_main, l_ccc, l_crps = self._compute_task_loss(
            pred=pred_ccc,
            logits=aux.get("logits"),
            probs=aux.get("probs"),
            target=target,
            taus=taus,
            delta_tau_tilde=delta_tau_tilde,
            use_cohort_ccc_bank=True,
            sample_idx=sample_idx,
        )
        total_loss = loss_main + self.uni_weight * uni_loss + self.prox_weight * l_prox
        if return_parts:
            return total_loss, {
                "total": float(total_loss.detach().item()),
                "ccc": float(l_ccc.detach().item()),
                "crps": float(l_crps.detach().item()),
                "uni": float(uni_loss.detach().item()),
                "prox": float(l_prox.detach().item()),
            }
        return total_loss


RCMFNet = CPDMLNet
RCMFLoss = CPDMLLoss
CoherentRiskManifoldEncoder = GaussianEvidenceEncoder
TailAwareMarginalRiskEncoder = GaussianEvidenceEncoder
CorrelatedPrecisionStructuralFusion = TurnCorrelatedPrecisionSynergyFusion
UnifiedOrdinalHead = VarianceMatchedOrdinalHead
PMDDNet = CPDMLNet
ReDiMFNet = CPDMLNet
PMDDLoss = CPDMLLoss
ReDiMFLoss = CPDMLLoss
