import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/D-Vlog"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "d_vlog", "pt_cache_visual_clean")

TARGET_WIN_FRAMES = 5
MIN_SEGMENTS = 20
MAX_SEGMENTS = 200
NUM_LANDMARKS = 68
VISUAL_FEAT_DIM = NUM_LANDMARKS * 4


def resolve_dvlog_data_dir(dataset_root: str) -> str:
    if os.path.exists(os.path.join(dataset_root, "labels.csv")):
        return dataset_root
    sub = os.path.join(dataset_root, "dvlog-dataset")
    if os.path.exists(os.path.join(sub, "labels.csv")):
        return sub
    raise FileNotFoundError(f"Not found in {dataset_root} or {sub} does not contain labels.csv")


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


def _dedrift_landmarks_68(v_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    t_len = int(v_sub.shape[0])
    finite_mask = np.isfinite(v_sub).all(axis=-1)
    v_clean = np.nan_to_num(v_sub.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nonzero_mask = np.abs(v_clean).sum(axis=-1) > 1e-8
    frame_valid = finite_mask & nonzero_mask

    pts = np.stack([v_clean[:, :NUM_LANDMARKS], v_clean[:, NUM_LANDMARKS : 2 * NUM_LANDMARKS]], axis=-1)
    pts_norm = np.zeros((t_len, NUM_LANDMARKS, 2), dtype=np.float64)

    if np.any(frame_valid):
        valid_pts = pts[frame_valid]
        centered = valid_pts - valid_pts.mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(np.sum(centered * centered, axis=-1), axis=1) + 1e-8)
        good_scale = rms > 1e-6

        idx_valid = np.flatnonzero(frame_valid)
        bad_idx = idx_valid[~good_scale]
        frame_valid[bad_idx] = False

        good_idx = idx_valid[good_scale]
        if len(good_idx) > 0:
            pts_scaled = centered[good_scale] / rms[good_scale][:, None, None]
            eye_l = pts_scaled[:, 36:42, :].mean(axis=1)
            eye_r = pts_scaled[:, 42:48, :].mean(axis=1)
            dx = eye_r[:, 0] - eye_l[:, 0]
            dy = eye_r[:, 1] - eye_l[:, 1]
            eye_dist = np.hypot(dx, dy)
            good_eye = eye_dist > 1e-4

            bad_eye_idx = good_idx[~good_eye]
            frame_valid[bad_eye_idx] = False

            final_idx = good_idx[good_eye]
            if len(final_idx) > 0:
                pts_g = pts_scaled[good_eye]
                ed = eye_dist[good_eye][:, None]
                cos_t = dx[good_eye][:, None] / ed
                sin_t = dy[good_eye][:, None] / ed
                x = pts_g[:, :, 0]
                y = pts_g[:, :, 1]
                x_rot = x * cos_t + y * sin_t
                y_rot = -x * sin_t + y * cos_t
                pts_norm[final_idx] = np.stack([x_rot, y_rot], axis=-1)

    return pts_norm, frame_valid


def extract_dvlog_visual_segments(
    dataset_root: str = DATASET_ROOT,
    output_dir: str = OUTPUT_DIR,
    overwrite: bool = False,
):
    data_dir = resolve_dvlog_data_dir(dataset_root)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    print(f"Loading D-Vlog labels.csv (N={len(df)}): {data_dir}")
    print(
        f"2D similarity-normalized 68-landmark visual segment mode "
        f"(centroid/scale/eye-line aligned -> rel_mean[136] + rel_std[136] = {VISUAL_FEAT_DIM}D) -> {output_dir}"
    )

    success_count = 0
    total_segs = 0
    valid_segs = 0
    valid_subjects = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="D-Vlog Camera-Invariant Visual Segments"):
        pid = str(row["index"]).strip()
        sub_dir = os.path.join(data_dir, pid)
        a_path = os.path.join(sub_dir, f"{pid}_acoustic.npy")
        v_path = os.path.join(sub_dir, f"{pid}_visual.npy")
        save_path = os.path.join(output_dir, f"{pid}_visual.pth")

        if not overwrite and os.path.exists(save_path):
            cached = torch.load(save_path, map_location="cpu", weights_only=False)
            if isinstance(cached, dict) and "visual_turns" in cached and "visual_valid" in cached:
                vv = cached["visual_valid"].bool()
                total_segs += int(vv.numel())
                n_vs = int(vv.sum().item())
                valid_segs += n_vs
                if n_vs > 0:
                    valid_subjects += 1
                success_count += 1
                continue

        if not os.path.exists(v_path):
            print(f"Missing visual file, skipping: {v_path}")
            continue

        v_raw = np.load(v_path)
        t_v = int(v_raw.shape[0])
        t_a = _read_npy_num_frames(a_path)
        t_common = min(t_a, t_v) if t_a > 0 else t_v

        bounds = compute_segment_bounds(t_common)
        if not bounds:
            continue

        if v_raw.ndim != 2 or v_raw.shape[1] < 2 * NUM_LANDMARKS:
            raise RuntimeError(f"{v_path} expected 68-landmark 2D array [T, 136], got shape={v_raw.shape}")

        pts_norm, frame_valid = _dedrift_landmarks_68(v_raw[:t_common])
        l_segs = len(bounds)
        seg_feats = np.zeros((l_segs, VISUAL_FEAT_DIM), dtype=np.float32)
        seg_valid = np.zeros(l_segs, dtype=bool)

        for k, (s, e) in enumerate(bounds):
            if e <= s:
                continue
            m_seg = frame_valid[s:e]
            if not np.any(m_seg):
                continue
            p_seg = pts_norm[s:e]
            p_valid = p_seg[m_seg]


            rel_mean = np.concatenate([p_valid[:, :, 0].mean(axis=0), p_valid[:, :, 1].mean(axis=0)], axis=0)
            if p_valid.shape[0] > 1:
                rel_std = np.concatenate([p_valid[:, :, 0].std(axis=0), p_valid[:, :, 1].std(axis=0)], axis=0)
            else:
                rel_std = np.zeros(2 * NUM_LANDMARKS, dtype=np.float64)

            vec = np.concatenate([rel_mean, rel_std], axis=0)
            seg_feats[k] = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            seg_valid[k] = True

        visual_turns = torch.from_numpy(seg_feats)
        visual_valid = torch.from_numpy(seg_valid)
        visual_turns[~visual_valid] = 0.0

        total_segs += l_segs
        n_vs = int(visual_valid.sum().item())
        valid_segs += n_vs
        if n_vs > 0:
            valid_subjects += 1

        torch.save(
            {
                "pid": pid,
                "num_turns": l_segs,
                "t_common": t_common,
                "visual_turns": visual_turns,
                "visual_valid": visual_valid,
            },
            save_path,
        )
        success_count += 1

    valid_rate = (100.0 * valid_segs / total_segs) if total_segs > 0 else 0.0
    print(
        f"\nFinished D-Vlog visual segment extraction. Processed={success_count}/{len(df)} | "
        f"valid_visual_subjects={valid_subjects}/{success_count} | "
        f"valid_segs={valid_segs}/{total_segs} ({valid_rate:.2f}%)"
    )
    assert valid_segs > 0, "No valid D-Vlog visual segments found."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Camera-invariant 68-landmark segment kinematics extraction for D-Vlog (CP-DML)"
    )
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="D-Vlog dataset root directory")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="Visual segment cache directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cache files")
    args = parser.parse_args()
    extract_dvlog_visual_segments(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
