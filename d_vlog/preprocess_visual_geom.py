import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/D-Vlog"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_geom", "d_vlog", "pt_cache_visual_geom")

TARGET_WIN_FRAMES = 5
MIN_SEGMENTS = 20
MAX_SEGMENTS = 200
NUM_LANDMARKS = 68
LOCAL_DIM = 39
VISUAL_FEAT_DIM = LOCAL_DIM * 2


def resolve_dvlog_data_dir(dataset_root: str) -> str:
    if os.path.exists(os.path.join(dataset_root, "labels.csv")):
        return dataset_root
    sub = os.path.join(dataset_root, "dvlog-dataset")
    if os.path.exists(os.path.join(sub, "labels.csv")):
        return sub
    raise FileNotFoundError(f"labels.csv not found under {dataset_root}")


def compute_segment_bounds(
    t_common: int,
    target_win: int = TARGET_WIN_FRAMES,
    min_segs: int = MIN_SEGMENTS,
    max_segs: int = MAX_SEGMENTS,
) -> List[Tuple[int, int]]:
    if t_common <= 0:
        return []
    l_target = max(min_segs, min(max_segs, t_common // max(target_win, 1)))
    l_segs = min(t_common, l_target)
    return [
        (int(round(k * t_common / l_segs)), int(round((k + 1) * t_common / l_segs)))
        for k in range(l_segs)
    ]


def _read_npy_num_frames(npy_path: str) -> int:
    if not os.path.exists(npy_path):
        return 0
    arr = np.load(npy_path, mmap_mode="r")
    return int(arr.shape[0]) if arr.ndim >= 1 else 0


def _extract_frame_kinematics(v_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    t_len = int(v_sub.shape[0])
    finite_mask = np.isfinite(v_sub).all(axis=-1)
    v_clean = np.nan_to_num(v_sub.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nonzero_mask = np.abs(v_clean).sum(axis=-1) > 1e-8
    frame_valid = finite_mask & nonzero_mask

    pts_norm = np.zeros((t_len, NUM_LANDMARKS, 2), dtype=np.float64)
    expr_f = np.zeros((t_len, 10), dtype=np.float64)
    prop_f = np.zeros((t_len, 3), dtype=np.float64)
    final_valid = np.zeros(t_len, dtype=bool)

    if np.any(frame_valid):
        idx = np.flatnonzero(frame_valid)
        vv = v_clean[idx]
        pts = np.stack([vv[:, :NUM_LANDMARKS], vv[:, NUM_LANDMARKS : 2 * NUM_LANDMARKS]], axis=-1)
        cent = pts - pts.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(np.sum(cent * cent, axis=-1), axis=1) + 1e-8)
        ok1 = rms > 1e-6
        idx, pts, rms = idx[ok1], cent[ok1], rms[ok1]
        if len(idx) > 0:
            pts = pts / rms[:, None, None]
            el = pts[:, 36:42, :].mean(axis=1)
            er = pts[:, 42:48, :].mean(axis=1)
            dx = er[:, 0] - el[:, 0]
            dy = er[:, 1] - el[:, 1]
            ed = np.hypot(dx, dy)
            ok2 = ed > 1e-4
            idx, pts, dx, dy, ed = idx[ok2], pts[ok2], dx[ok2], dy[ok2], ed[ok2]
            if len(idx) > 0:
                ct = dx[:, None] / ed[:, None]
                st = dy[:, None] / ed[:, None]
                xr = pts[:, :, 0] * ct + pts[:, :, 1] * st
                yr = -pts[:, :, 0] * st + pts[:, :, 1] * ct
                pts_norm[idx] = np.stack([xr, yr], axis=-1)
                final_valid[idx] = True

                def dist(i: int, j: int) -> np.ndarray:
                    return np.hypot(xr[:, i] - xr[:, j], yr[:, i] - yr[:, j])

                expr_f[idx] = np.stack([
                    (dist(37, 41) + dist(38, 40)) / (2.0 * np.maximum(dist(36, 39), 1e-4)),
                    (dist(43, 47) + dist(44, 46)) / (2.0 * np.maximum(dist(42, 45), 1e-4)),
                    (dist(50, 58) + dist(51, 57) + dist(52, 56)) / (3.0 * np.maximum(dist(48, 54), 1e-4)),
                    (dist(61, 67) + dist(62, 66) + dist(63, 65)) / (3.0 * np.maximum(dist(60, 64), 1e-4)),
                    (dist(19, 37) + dist(20, 38)) / 2.0,
                    (dist(23, 43) + dist(24, 44)) / 2.0,
                    dist(21, 22),
                    yr[:, 48] - yr[:, 62],
                    yr[:, 54] - yr[:, 62],
                    dist(48, 54),
                ], axis=1)
                prop_f[idx] = np.stack([dist(27, 33), dist(8, 27), dist(0, 16)], axis=1)

    flat = pts_norm.reshape(t_len, 2 * NUM_LANDMARKS)
    expr_vel = np.zeros((t_len, 10), dtype=np.float64)
    dflat = np.zeros(t_len, dtype=np.float64)
    if t_len > 1:
        both = final_valid[1:] & final_valid[:-1]
        expr_vel[1:][both] = np.abs(expr_f[1:][both] - expr_f[:-1][both])
        dflat[1:][both] = np.abs(flat[1:][both] - flat[:-1][both]).mean(axis=1)

    return expr_f, prop_f, expr_vel, dflat, final_valid


def extract_dvlog_visual_geom(
    dataset_root: str = DATASET_ROOT,
    output_dir: str = OUTPUT_DIR,
    overwrite: bool = False,
) -> None:
    data_dir = resolve_dvlog_data_dir(dataset_root)
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    print(f"Extracting camera-invariant 78D visual kinematics -> {output_dir} (N={len(df)})")

    total_segs = 0
    valid_segs = 0
    valid_subs = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="D-Vlog Visual Geom (78D)"):
        pid = str(row["index"]).strip()
        sub_dir = os.path.join(data_dir, pid)
        a_path = os.path.join(sub_dir, f"{pid}_acoustic.npy")
        v_path = os.path.join(sub_dir, f"{pid}_visual.npy")
        save_path = os.path.join(output_dir, f"{pid}_visual.pth")
        if not overwrite and os.path.exists(save_path):
            continue
        v_raw = np.load(v_path)
        t_v = int(v_raw.shape[0])
        t_a = _read_npy_num_frames(a_path)
        t_common = min(t_a, t_v) if t_a > 0 else t_v
        bounds = compute_segment_bounds(t_common)
        if not bounds:
            continue

        expr_f, prop_f, expr_vel, dflat, final_valid = _extract_frame_kinematics(v_raw[:t_common])
        l_segs = len(bounds)
        local_feats = np.zeros((l_segs, LOCAL_DIM), dtype=np.float64)
        seg_valid = np.zeros(l_segs, dtype=bool)

        for k, (s, e) in enumerate(bounds):
            if e <= s:
                continue
            vm = final_valid[s:e]
            if not np.any(vm):
                continue
            ef = expr_f[s:e][vm]
            pf = prop_f[s:e][vm]
            ev = expr_vel[s:e][vm]
            dfv = dflat[s:e][vm]
            e_std = ef.std(axis=0) if len(ef) > 1 else np.zeros(10, dtype=np.float64)
            p_std = pf.std(axis=0) if len(pf) > 1 else np.zeros(3, dtype=np.float64)
            d_std = float(dfv.std()) if len(dfv) > 1 else 0.0
            local_feats[k] = np.concatenate([
                ef.mean(axis=0), e_std, ev.mean(axis=0),
                pf.mean(axis=0), p_std,
                np.array([float(dfv.mean()), d_std, float(dfv.max())], dtype=np.float64),
            ])
            seg_valid[k] = True

        full_feats = np.zeros((l_segs, VISUAL_FEAT_DIM), dtype=np.float32)
        if np.any(seg_valid):
            v_mean = local_feats[seg_valid].mean(axis=0, keepdims=True)
            abs_dev = np.abs(local_feats[seg_valid] - v_mean)
            combined = np.concatenate([local_feats[seg_valid], abs_dev], axis=1)
            full_feats[seg_valid] = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            valid_subs += 1

        total_segs += l_segs
        valid_segs += int(seg_valid.sum())
        torch.save({
            "pid": pid,
            "num_turns": l_segs,
            "t_common": t_common,
            "visual_turns": torch.from_numpy(full_feats),
            "visual_valid": torch.from_numpy(seg_valid),
        }, save_path)

    print(f"Done! valid_subs={valid_subs}/{len(df)}, valid_segs={valid_segs}/{total_segs} ({100*valid_segs/max(total_segs,1):.2f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", type=str, default=DATASET_ROOT)
    ap.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    extract_dvlog_visual_geom(args.dataset_root, args.output_dir, args.overwrite)
