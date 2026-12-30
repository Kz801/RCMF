import argparse
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/D-Vlog"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "d_vlog", "pt_cache_audio_clean")

TARGET_WIN_FRAMES = 5
MIN_SEGMENTS = 20
MAX_SEGMENTS = 200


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


def extract_dvlog_audio_segments(
    dataset_root: str = DATASET_ROOT,
    output_dir: str = OUTPUT_DIR,
    overwrite: bool = False,
):
    data_dir = resolve_dvlog_data_dir(dataset_root)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    print(f"Loading D-Vlog labels.csv (N={len(df)}): {data_dir}")
    print(f"Acoustic segment aggregation mode (25D acoustic.npy -> [mean(25), std(25)] = 50D, L in [20, 200]) -> {output_dir}")

    success_count = 0
    total_segs = 0
    valid_segs = 0
    feat_dim: int = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="D-Vlog Pure Audio Segment Extraction"):
        pid = str(row["index"]).strip()
        sub_dir = os.path.join(data_dir, pid)
        a_path = os.path.join(sub_dir, f"{pid}_acoustic.npy")
        v_path = os.path.join(sub_dir, f"{pid}_visual.npy")
        save_path = os.path.join(output_dir, f"{pid}_audio.pth")

        if not overwrite and os.path.exists(save_path):
            cached = torch.load(save_path, map_location="cpu", weights_only=False)
            if isinstance(cached, dict) and "audio_turns" in cached and "audio_valid" in cached:
                av = cached["audio_valid"].bool()
                total_segs += int(av.numel())
                valid_segs += int(av.sum().item())
                if cached["audio_turns"].ndim == 2:
                    feat_dim = int(cached["audio_turns"].size(1))
                success_count += 1
                continue

        if not os.path.exists(a_path):
            print(f"Missing audio file, skipping: {a_path}")
            continue

        a_raw = np.load(a_path)
        if a_raw.ndim == 1:
            a_raw = a_raw[:, None]
        t_a = int(a_raw.shape[0])
        d_raw = int(a_raw.shape[1])
        t_v = _read_npy_num_frames(v_path)
        t_common = min(t_a, t_v) if t_v > 0 else t_a

        bounds = compute_segment_bounds(t_common)
        if not bounds:
            continue

        a_sub = a_raw[:t_common]
        finite_mask = np.isfinite(a_sub).all(axis=-1)
        a_clean = np.nan_to_num(a_sub.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        nonzero_mask = np.abs(a_clean).sum(axis=-1) > 1e-8
        frame_valid = finite_mask & nonzero_mask
        a_clean[~frame_valid] = 0.0

        out_dim = d_raw * 2
        feat_dim = out_dim
        l_segs = len(bounds)
        seg_feats = np.zeros((l_segs, out_dim), dtype=np.float32)
        seg_valid = np.zeros(l_segs, dtype=bool)

        for k, (s, e) in enumerate(bounds):
            if e <= s:
                continue
            vm = frame_valid[s:e]
            if not np.any(vm):
                continue
            vals = a_clean[s:e][vm]
            m_vec = vals.mean(axis=0)
            s_vec = vals.std(axis=0) if vals.shape[0] > 1 else np.zeros(d_raw, dtype=np.float64)
            seg_feats[k] = np.nan_to_num(
                np.concatenate([m_vec, s_vec], axis=0), nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32)
            seg_valid[k] = True

        audio_turns = torch.from_numpy(seg_feats)
        audio_valid = torch.from_numpy(seg_valid)
        audio_turns[~audio_valid] = 0.0

        total_segs += l_segs
        valid_segs += int(audio_valid.sum().item())

        torch.save(
            {
                "pid": pid,
                "num_turns": l_segs,
                "t_common": t_common,
                "audio_turns": audio_turns,
                "audio_valid": audio_valid,
            },
            save_path,
        )
        success_count += 1

    valid_rate = (100.0 * valid_segs / total_segs) if total_segs > 0 else 0.0
    print(
        f"\nFinished D-Vlog audio segment extraction. Processed={success_count}/{len(df)} | "
        f"dim={feat_dim} | valid_segs={valid_segs}/{total_segs} ({valid_rate:.2f}%)"
    )
    assert valid_segs > 0, "No valid D-Vlog audio segments found."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pure time-aligned segment audio aggregation for D-Vlog (CP-DML)"
    )
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="D-Vlog dataset root directory")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="Audio segment cache directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cache files")
    args = parser.parse_args()
    extract_dvlog_audio_segments(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
