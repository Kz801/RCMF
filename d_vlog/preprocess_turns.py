import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/D-Vlog"
DEFAULT_AUDIO_DIR = os.path.join(PROJECT_ROOT, "data", "d_vlog", "pt_cache_audio_clean")
DEFAULT_VISUAL_DIR = os.path.join(PROJECT_ROOT, "data", "d_vlog", "pt_cache_visual_clean")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "d_vlog", "pt_cache_turns_clean")


def resolve_dvlog_data_dir(dataset_root: str) -> str:
    if os.path.exists(os.path.join(dataset_root, "labels.csv")):
        return dataset_root
    sub = os.path.join(dataset_root, "dvlog-dataset")
    if os.path.exists(os.path.join(sub, "labels.csv")):
        return sub
    raise FileNotFoundError(f"Not found in {dataset_root} or {sub} does not contain labels.csv")


def _parse_binary_label(raw_val) -> float:
    s = str(raw_val).strip().lower()
    if s in ("depression", "depressed", "1", "1.0", "true", "pos", "positive"):
        return 1.0
    if s in ("normal", "control", "healthy", "0", "0.0", "false", "neg", "negative"):
        return 0.0
    return 1.0 if float(raw_val) >= 0.5 else 0.0


def _parse_split(raw_fold) -> str:
    s = str(raw_fold).strip().lower()
    if s in ("train", "tr"):
        return "train"
    if s in ("valid", "val", "dev", "validation"):
        return "dev"
    if s in ("test", "te"):
        return "test"
    raise ValueError(f"Unknown D-Vlog fold name: {raw_fold!r}")


def build_dvlog_turns(
    dataset_root: str = DATASET_ROOT,
    audio_dir: str = DEFAULT_AUDIO_DIR,
    visual_dir: str = DEFAULT_VISUAL_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
):
    data_dir = resolve_dvlog_data_dir(dataset_root)
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    print(f"Reading labels.csv (N={len(df)}), assembling aligned audio-visual segment cache -> {output_dir}")

    split_labels: Dict[str, List[float]] = {"train": [], "dev": [], "test": []}
    lengths: List[int] = []
    missing_cache = []
    success_count = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="D-Vlog Turn Cache Assembly"):
        pid = str(row["index"]).strip()
        split = _parse_split(row["fold"])
        label_val = _parse_binary_label(row["label"])

        a_path = os.path.join(audio_dir, f"{pid}_audio.pth")
        v_path = os.path.join(visual_dir, f"{pid}_visual.pth")
        if not os.path.exists(a_path) or not os.path.exists(v_path):
            missing_cache.append(pid)
            continue

        a_obj = torch.load(a_path, map_location="cpu", weights_only=False)
        v_obj = torch.load(v_path, map_location="cpu", weights_only=False)

        audio_turns = torch.nan_to_num(a_obj["audio_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        audio_valid = a_obj["audio_valid"].bool().view(-1)
        visual_turns = torch.nan_to_num(v_obj["visual_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        visual_valid = v_obj["visual_valid"].bool().view(-1)

        k = min(
            int(audio_turns.size(0)),
            int(audio_valid.numel()),
            int(visual_turns.size(0)),
            int(visual_valid.numel()),
        )
        if k == 0:
            continue

        audio_turns = audio_turns[:k]
        audio_valid = audio_valid[:k]
        visual_turns = visual_turns[:k]
        visual_valid = visual_valid[:k]

        audio_turns[~audio_valid] = 0.0
        visual_turns[~visual_valid] = 0.0

        torch.save(
            {
                "pid": pid,
                "split": split,
                "label": torch.tensor(label_val, dtype=torch.float32),
                "num_turns": k,
                "audio_turns": audio_turns,
                "visual_turns": visual_turns,
                "audio_valid": audio_valid,
                "visual_valid": visual_valid,
            },
            os.path.join(output_dir, f"{pid}_turns.pth"),
        )
        split_labels[split].append(label_val)
        lengths.append(k)
        success_count += 1

    if missing_cache:
        print(f"Total {len(missing_cache)} samples missing audio or visual segment cache: {missing_cache[:10]}")

    len_arr = np.asarray(lengths, dtype=np.int64) if lengths else np.zeros(1, dtype=np.int64)
    print(
        f"\nFinished D-Vlog audio-visual turn cache. Processed {success_count} samples: {output_dir}\n"
        f"Segment length L: min={len_arr.min()}, median={np.median(len_arr):.0f}, max={len_arr.max()}"
    )
    for sp in ("train", "dev", "test"):
        vals = split_labels[sp]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            pos = int((arr >= 0.5).sum())
            print(f"  [{sp:5s}] N={len(arr):3d} | Pos(depression)={pos}, Neg(normal)={len(arr)-pos} ({100.0*pos/len(arr):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Assemble 1:1 segment-aligned {A, V} cache for D-Vlog (CP-DML)"
    )
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="D-Vlog dataset root directory")
    parser.add_argument("--audio_dir", type=str, default=DEFAULT_AUDIO_DIR, help="Audio segment cache directory")
    parser.add_argument("--visual_dir", type=str, default=DEFAULT_VISUAL_DIR, help="Visual segment cache directory")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output turn cache directory")
    args = parser.parse_args()
    build_dvlog_turns(
        dataset_root=args.dataset_root,
        audio_dir=args.audio_dir,
        visual_dir=args.visual_dir,
        output_dir=args.output_dir,
    )
