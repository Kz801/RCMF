import argparse
import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/DAIC-WOZ"
DATA_DIR = os.path.join(DATASET_ROOT, "daicwoz_zips")
CACHE_ROOT = os.path.join(PROJECT_ROOT, "data", "daic_woz")

DEFAULT_AUDIO_DIR = os.path.join(CACHE_ROOT, "pt_cache_audio_wavlm_clean")
DEFAULT_TEXT_DIR = os.path.join(CACHE_ROOT, "pt_cache_text_clean")
DEFAULT_OUTPUT_DIR = os.path.join(CACHE_ROOT, "pt_cache_turns_clean")

POSE_COLS = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]
GAZE_COLS = [
    "x_0", "y_0", "z_0", "x_1", "y_1", "z_1",
    "x_h0", "y_h0", "z_h0", "x_h1", "y_h1", "z_h1",
]


def _normalize_pid(raw_pid) -> str:
    s = str(raw_pid).strip()
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        return s


def load_openface_feature(file_path, target_dim: int, col_selector, fixed_order_cols=None):

    empty_stream = {
        "feat": torch.empty(0, target_dim, dtype=torch.float32),
        "success": torch.empty(0, dtype=torch.bool),
        "timestamps": None,
        "is_sorted": False,
    }
    if not os.path.exists(file_path):
        return empty_stream

    try:
        df = pd.read_csv(file_path, sep=r",\s*", engine="python")
        df.columns = [str(c).strip() for c in df.columns]

        if fixed_order_cols is not None:
            feat_np = np.zeros((len(df), target_dim), dtype=np.float32)
            found_any = False
            for idx, col_name in enumerate(fixed_order_cols[:target_dim]):
                if col_name in df.columns:
                    feat_np[:, idx] = (
                        pd.to_numeric(df[col_name], errors="coerce")
                        .fillna(0.0)
                        .values.astype(np.float32)
                    )
                    found_any = True
            if not found_any:
                return empty_stream
        else:
            valid_cols = col_selector(df)
            if len(valid_cols) == 0:
                return empty_stream
            raw_np = (
                df[valid_cols[:target_dim]]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(0.0)
                .values.astype(np.float32)
            )
            if raw_np.shape[1] < target_dim:
                feat_np = np.zeros((len(df), target_dim), dtype=np.float32)
                feat_np[:, :raw_np.shape[1]] = raw_np
            else:
                feat_np = raw_np

        if "success" in df.columns:
            success_np = pd.to_numeric(df["success"], errors="coerce").fillna(0.0).values == 1.0
        else:
            success_np = np.ones(len(df), dtype=bool)

        feat_np = np.nan_to_num(feat_np, nan=0.0, posinf=0.0, neginf=0.0)
        feat_np[~success_np] = 0.0

        ts_cols = [c for c in df.columns if c.lower() == "timestamp"]
        timestamps = None
        is_sorted = False
        if len(ts_cols) > 0:
            ts_np = pd.to_numeric(df[ts_cols[0]], errors="coerce").values.astype(np.float64)
            ts_t = torch.from_numpy(ts_np)
            if ts_t.numel() > 0 and torch.isfinite(ts_t).any():
                timestamps = ts_t
                if ts_t.numel() <= 1:
                    is_sorted = bool(torch.isfinite(ts_t).all())
                else:
                    is_sorted = bool(torch.isfinite(ts_t).all() and (ts_t[1:] >= ts_t[:-1]).all())

        return {
            "feat": torch.from_numpy(feat_np),
            "success": torch.from_numpy(success_np),
            "timestamps": timestamps,
            "is_sorted": is_sorted,
        }
    except Exception as e:
        print(f"Failed to parse {file_path} failed: {e}")
        return empty_stream


def _crop_valid_vis_turn(stream: dict, start_t: float, stop_t: float, target_dim: int, openface_fps: float = 30.0):

    feat = stream["feat"]
    success = stream["success"]
    timestamps = stream["timestamps"]

    if feat.size(0) == 0 or not (np.isfinite(start_t) and np.isfinite(stop_t)) or stop_t <= start_t:
        return torch.zeros(1, target_dim, dtype=torch.float32), False

    if timestamps is not None:
        if stream["is_sorted"]:
            idx_l = int(torch.searchsorted(timestamps, float(start_t), right=False).item())
            idx_r = int(torch.searchsorted(timestamps, float(stop_t), right=False).item())
            if idx_r <= idx_l:
                return torch.zeros(1, target_dim, dtype=torch.float32), False
            succ_slice = success[idx_l:idx_r]
            valid_chunk = feat[idx_l:idx_r][succ_slice]
        else:
            in_turn = torch.isfinite(timestamps) & (timestamps >= float(start_t)) & (timestamps < float(stop_t))
            valid_mask = in_turn & success
            valid_chunk = feat[valid_mask]
    else:
        vis_start_idx = max(0, int(start_t * openface_fps))
        vis_end_idx = min(feat.size(0), int(stop_t * openface_fps))
        if vis_end_idx <= vis_start_idx:
            return torch.zeros(1, target_dim, dtype=torch.float32), False
        succ_slice = success[vis_start_idx:vis_end_idx]
        valid_chunk = feat[vis_start_idx:vis_end_idx][succ_slice]

    if valid_chunk.size(0) == 0:
        return torch.zeros(1, target_dim, dtype=torch.float32), False

    return torch.nan_to_num(valid_chunk, nan=0.0), True


def preprocess_visual_and_build_turns(
    audio_dir: str = DEFAULT_AUDIO_DIR,
    text_dir: str = DEFAULT_TEXT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
):
    if not os.path.isdir(audio_dir) or not any(f.endswith("_wavlm.pth") for f in os.listdir(audio_dir)):
        raise FileNotFoundError(
            f"Audio cache not found or empty: {audio_dir}\n"
            f"Run preprocess_audio.py first or pass --audio_dir."
        )
    if not os.path.isdir(text_dir) or not any(f.endswith("_text.pth") for f in os.listdir(text_dir)):
        raise FileNotFoundError(
            f"Text cache not found or empty: {text_dir}\n"
            f"Run preprocess_text.py first or pass --text_dir."
        )

    os.makedirs(output_dir, exist_ok=True)

    splits = ["train", "dev", "test"]
    OPENFACE_FPS = 30.0

    print("=" * 60)
    print("Building participant-only aligned multimodal turn cache...")
    print(f"   Audio cache dir: {audio_dir}")
    print(f"   Text  cache dir: {text_dir}")
    print(f"   Output cache dir: {output_dir}")
    print("=" * 60)

    success_count = 0
    for split in splits:
        if split == "test":
            label_path = os.path.join(DATASET_ROOT, "full_test_split.csv")
            if not os.path.exists(label_path):
                label_path = os.path.join(DATASET_ROOT, "test_split_Depression_AVEC2017.csv")
        else:
            label_path = os.path.join(DATASET_ROOT, f"{split}_split_Depression_AVEC2017.csv")

        if not os.path.exists(label_path):
            continue

        df_label = pd.read_csv(label_path)
        label_cols = [c for c in df_label.columns if "PHQ" in c.upper() and "SCORE" in c.upper()]
        label_col = label_cols[0] if len(label_cols) > 0 else None
        id_cols = [c for c in df_label.columns if c.lower() == "participant_id"]
        id_col = id_cols[0] if len(id_cols) > 0 else df_label.columns[0]

        df_label["_norm_pid"] = df_label[id_col].apply(_normalize_pid)
        raw_pids = df_label["_norm_pid"].tolist()

        for pid in tqdm(raw_pids, desc=f"Processing {split.upper()} Participant-Only Turns"):
            save_path = os.path.join(output_dir, f"{pid}_turns.pth")

            folder_path = os.path.join(DATA_DIR, f"{pid}_P")
            transcript_path = os.path.join(folder_path, f"{pid}_TRANSCRIPT.csv")
            wavlm_path = os.path.join(audio_dir, f"{pid}_wavlm.pth")
            text_path = os.path.join(text_dir, f"{pid}_text.pth")

            if (
                not os.path.exists(folder_path)
                or not os.path.exists(transcript_path)
                or not os.path.exists(wavlm_path)
                or not os.path.exists(text_path)
            ):
                missing = [
                    name
                    for name, p in [
                        ("folder", folder_path),
                        ("transcript", transcript_path),
                        ("audio_cache", wavlm_path),
                        ("text_cache", text_path),
                    ]
                    if not os.path.exists(p)
                ]
                print(f"Warning: {pid} missing required input ({', '.join(missing)}), skipping.")
                continue

            matched = df_label[df_label["_norm_pid"] == pid]
            if label_col is not None and len(matched) > 0 and pd.notna(matched[label_col].values[0]):
                label_val = float(matched[label_col].values[0])
            else:
                label_val = -1.0


            wavlm_obj = torch.load(wavlm_path, map_location="cpu", weights_only=False)
            required_audio_keys = ("wavlm_turns", "wavlm_layer_means", "audio_valid")
            if not isinstance(wavlm_obj, dict) or any(k not in wavlm_obj for k in required_audio_keys):
                raise RuntimeError(
                    f"{wavlm_path} missing required field {required_audio_keys}; re-run preprocess_audio.py."
                )
            wavlm_turns = torch.nan_to_num(wavlm_obj["wavlm_turns"].float(), nan=0.0)
            wavlm_layer_means = torch.nan_to_num(wavlm_obj["wavlm_layer_means"].float(), nan=0.0).clamp(-65000.0, 65000.0).to(torch.float16)
            audio_valid_src = wavlm_obj["audio_valid"].bool()
            if wavlm_turns.size(0) == 0:
                continue
            audio_dim = int(wavlm_turns.size(1))
            num_audio_layers = int(wavlm_layer_means.size(1))
            layer_hidden_dim = int(wavlm_layer_means.size(2))


            text_obj = torch.load(text_path, map_location="cpu", weights_only=False)
            required_text_keys = ("text_turns", "text_valid")
            if not isinstance(text_obj, dict) or any(k not in text_obj for k in required_text_keys):
                raise RuntimeError(
                    f"{text_path} missing required field {required_text_keys}; re-run preprocess_text.py."
                )
            text_turns = torch.nan_to_num(text_obj["text_turns"].float(), nan=0.0)
            text_valid_src = text_obj["text_valid"].bool()
            if text_turns.size(0) == 0:
                continue
            text_dim = int(text_turns.size(1))


            au_path = os.path.join(folder_path, f"{pid}_CLNF_AUs.txt")
            pose_path = os.path.join(folder_path, f"{pid}_CLNF_pose.txt")
            gaze_path = os.path.join(folder_path, f"{pid}_CLNF_gaze.txt")

            vis_data = {
                "au": load_openface_feature(
                    au_path, 20, lambda df: [c for c in df.columns if c.startswith("AU")]
                ),
                "pose": load_openface_feature(
                    pose_path, 6, None, fixed_order_cols=POSE_COLS
                ),
                "gaze": load_openface_feature(
                    gaze_path, 12, None, fixed_order_cols=GAZE_COLS
                ),
            }


            df_tr = pd.read_csv(transcript_path, sep="\t", engine="python").fillna("")
            df_tr.columns = [str(c).strip().lower().replace('"', "") for c in df_tr.columns]

            start_col = [c for c in df_tr.columns if "start" in c][0]
            stop_col = [c for c in df_tr.columns if "stop" in c][0]
            speaker_col = [c for c in df_tr.columns if "speaker" in c][0]

            turn_text_list = []
            turn_wavlm_list = []
            turn_layer_means_list = []
            turn_au_list = []
            turn_pose_list = []
            turn_gaze_list = []

            audio_valid_list = []
            text_valid_list = []
            visual_valid_list = []

            part_turn_idx = 0

            for _, row in df_tr.iterrows():
                speaker = str(row[speaker_col]).strip().strip('"').lower()
                try:
                    start_t = float(row[start_col])
                    stop_t = float(row[stop_col])
                except (ValueError, TypeError):
                    continue

                if speaker != "participant":
                    continue

                if part_turn_idx < wavlm_turns.size(0):
                    wavlm_chunk = wavlm_turns[part_turn_idx]
                    layer_chunk = wavlm_layer_means[part_turn_idx]
                    a_ok = bool(audio_valid_src[part_turn_idx].item())
                else:
                    wavlm_chunk = torch.zeros(audio_dim, dtype=torch.float32)
                    layer_chunk = torch.zeros(num_audio_layers, layer_hidden_dim, dtype=torch.float16)
                    a_ok = False

                if part_turn_idx < text_turns.size(0):
                    text_chunk = text_turns[part_turn_idx]
                    t_ok = bool(text_valid_src[part_turn_idx].item())
                else:
                    text_chunk = torch.zeros(text_dim, dtype=torch.float32)
                    t_ok = False

                part_turn_idx += 1

                au_chunk, au_ok = _crop_valid_vis_turn(vis_data["au"], start_t, stop_t, 20, OPENFACE_FPS)
                pose_chunk, pose_ok = _crop_valid_vis_turn(vis_data["pose"], start_t, stop_t, 6, OPENFACE_FPS)
                gaze_chunk, gaze_ok = _crop_valid_vis_turn(vis_data["gaze"], start_t, stop_t, 12, OPENFACE_FPS)
                v_ok = bool(au_ok or pose_ok or gaze_ok)

                turn_text_list.append(text_chunk)
                turn_wavlm_list.append(wavlm_chunk)
                turn_layer_means_list.append(layer_chunk)
                turn_au_list.append(au_chunk)
                turn_pose_list.append(pose_chunk)
                turn_gaze_list.append(gaze_chunk)

                audio_valid_list.append(a_ok)
                text_valid_list.append(t_ok)
                visual_valid_list.append(v_ok)

            if part_turn_idx == 0:
                continue

            if part_turn_idx != wavlm_turns.size(0):
                print(
                    f"\nWarning: {pid} turn count mismatch: transcript={part_turn_idx}, wavlm={wavlm_turns.size(0)}"
                )
            if part_turn_idx != text_turns.size(0):
                print(
                    f"\nWarning: {pid} turn count mismatch: transcript={part_turn_idx}, text={text_turns.size(0)}"
                )

            turn_dict = {
                "pid": pid,
                "label": torch.tensor(label_val, dtype=torch.float32),
                "num_turns": part_turn_idx,
                "text_model_id": str(text_obj.get("model_id", "")),
                "text_turns": torch.stack(turn_text_list, dim=0).to(torch.float32),
                "wavlm_turns": torch.stack(turn_wavlm_list, dim=0).to(torch.float32),
                "wavlm_layer_means": torch.stack(turn_layer_means_list, dim=0).to(torch.float16),
                "au_turns": turn_au_list,
                "pose_turns": turn_pose_list,
                "gaze_turns": turn_gaze_list,
                "text_valid": torch.tensor(text_valid_list, dtype=torch.bool),
                "audio_valid": torch.tensor(audio_valid_list, dtype=torch.bool),
                "visual_valid": torch.tensor(visual_valid_list, dtype=torch.bool),
            }

            torch.save(turn_dict, save_path)
            success_count += 1

    print(f"\nFinished multimodal turn cache. Processed {success_count} subjects: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Lossless Participant-Only multimodal turn-aligned cache builder for CP-DML"
    )
    parser.add_argument("--audio_dir", type=str, default=DEFAULT_AUDIO_DIR, help="Audio feature cache directory")
    parser.add_argument("--text_dir", type=str, default=DEFAULT_TEXT_DIR, help="Text feature cache directory")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output aligned turn cache directory")
    args = parser.parse_args()
    preprocess_visual_and_build_turns(
        audio_dir=args.audio_dir,
        text_dir=args.text_dir,
        output_dir=args.output_dir,
    )
