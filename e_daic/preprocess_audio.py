import argparse
import os
import wave
from typing import Dict, List, Optional

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import WavLMModel

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/E-DAIC"
DATA_DIR = os.path.join(DATASET_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "e_daic", "pt_cache_audio_wavlm_clean")

DEFAULT_MODEL_ID = "microsoft/wavlm-large"
TARGET_SR = 16000
MIN_SAMPLES = 400
CHUNK_SAMPLES = 20 * TARGET_SR
OVERLAP_SAMPLES = 2 * TARGET_SR
STRIDE_SAMPLES = CHUNK_SAMPLES - OVERLAP_SAMPLES


def _normalize_pid(raw_pid) -> str:
    s = str(raw_pid).strip()
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        return s


def _find_audio_file(folder_path: str, raw_pid: str, pid: str) -> Optional[str]:
    candidates = [
        os.path.join(folder_path, f"{raw_pid}_AUDIO.wav"),
        os.path.join(folder_path, f"{raw_pid}_audio.wav"),
        os.path.join(folder_path, f"{pid}_AUDIO.wav"),
        os.path.join(folder_path, f"{pid}_audio.wav"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def _find_transcript_file(folder_path: str, raw_pid: str, pid: str) -> Optional[str]:
    candidates = [
        os.path.join(folder_path, f"{raw_pid}_Transcript.csv"),
        os.path.join(folder_path, f"{raw_pid}_TRANSCRIPT.csv"),
        os.path.join(folder_path, f"{raw_pid}_transcript.csv"),
        os.path.join(folder_path, f"{pid}_Transcript.csv"),
        os.path.join(folder_path, f"{pid}_TRANSCRIPT.csv"),
        os.path.join(folder_path, f"{pid}_transcript.csv"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def load_audio_16k_mono(wav_path: str, target_sr: int = TARGET_SR) -> np.ndarray:

    if HAS_SOUNDFILE:
        wav_data, sr = sf.read(wav_path)
        if wav_data.ndim > 1:
            wav_data = np.mean(wav_data, axis=1)
        wav_data = np.nan_to_num(np.asarray(wav_data, dtype=np.float32), nan=0.0)
        if sr != target_sr and len(wav_data) > 0:
            num_target_samples = max(1, int(len(wav_data) * target_sr / sr))
            wav_data = np.interp(
                np.linspace(0, len(wav_data), num_target_samples, endpoint=False),
                np.arange(len(wav_data)),
                wav_data,
            ).astype(np.float32)
        return wav_data

    with wave.open(wav_path, "rb") as w:
        sr = w.getframerate()
        n_ch = w.getnchannels()
        n_frames = w.getnframes()
        raw_bytes = w.readframes(n_frames)
        sampwidth = w.getsampwidth()
        dtype = np.int16 if sampwidth == 2 else (np.int32 if sampwidth == 4 else np.uint8)
        max_val = 32768.0 if sampwidth == 2 else (2147483648.0 if sampwidth == 4 else 128.0)
        audio = np.frombuffer(raw_bytes, dtype=dtype).astype(np.float32) / max_val
        if n_ch > 1:
            audio = audio.reshape(-1, n_ch).mean(axis=1)
        audio = np.nan_to_num(audio, nan=0.0)
        if sr != target_sr and len(audio) > 0:
            num_target_samples = max(1, int(len(audio) * target_sr / sr))
            audio = np.interp(
                np.linspace(0, len(audio), num_target_samples, endpoint=False),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
        return audio


def reconstruct_clinical_dialogue_turns(
    transcript_path: str,
    max_turn_duration: float = 30.0,
    merge_gap_threshold: float = 3.5,
) -> List[Dict[str, object]]:

    try:
        df = pd.read_csv(transcript_path, sep=None, engine="python").fillna("")
    except Exception:
        return []

    df.columns = [str(c).strip().lower().replace('"', "") for c in df.columns]
    start_cols = [c for c in df.columns if "start" in c]
    stop_cols = [c for c in df.columns if any(k in c for k in ["stop", "end"])]
    text_cols = [c for c in df.columns if any(k in c for k in ["text", "value", "transcript", "utt"])]
    speaker_cols = [c for c in df.columns if "speaker" in c]

    if not start_cols or not stop_cols or not text_cols:
        return []

    start_col = start_cols[0]
    stop_col = stop_cols[0]
    text_col = text_cols[0]
    speaker_col = speaker_cols[0] if speaker_cols else None

    raw_items = []
    for _, row in df.iterrows():
        if speaker_col is not None:
            speaker = str(row[speaker_col]).strip().strip('"').lower()
            if speaker != "participant":
                continue

        try:
            st = float(row[start_col])
            sp = float(row[stop_col])
        except (ValueError, TypeError):
            continue

        if not (np.isfinite(st) and np.isfinite(sp)):
            continue
        if sp <= st or (sp - st) < 0.25 or (sp - st) > 40.0:
            continue

        txt = str(row[text_col]).strip().strip('"')
        if txt and txt.lower() != "nan":
            raw_items.append({"start": st, "stop": sp, "text": txt})

    if not raw_items:
        return []

    raw_items.sort(key=lambda x: x["start"])

    clean_items = []
    for item in raw_items:
        if not clean_items:
            clean_items.append(item)
        else:
            prev = clean_items[-1]
            if item["start"] < prev["stop"]:
                prev["stop"] = max(prev["stop"], item["stop"])
                if item["text"] not in prev["text"]:
                    prev["text"] = prev["text"] + " " + item["text"]
            else:
                clean_items.append(item)

    merged_turns: List[Dict[str, object]] = []
    curr_turn = None

    for item in clean_items:
        if curr_turn is None:
            curr_turn = {
                "start": item["start"],
                "stop": item["stop"],
                "texts": [item["text"]],
            }
        else:
            gap = item["start"] - curr_turn["stop"]
            potential_dur = item["stop"] - curr_turn["start"]

            if gap <= merge_gap_threshold and potential_dur <= max_turn_duration:
                curr_turn["stop"] = max(curr_turn["stop"], item["stop"])
                curr_turn["texts"].append(item["text"])
            else:
                merged_turns.append({
                    "start": curr_turn["start"],
                    "stop": curr_turn["stop"],
                    "text": " ".join(curr_turn["texts"]),
                })
                curr_turn = {
                    "start": item["start"],
                    "stop": item["stop"],
                    "texts": [item["text"]],
                }

    if curr_turn is not None:
        merged_turns.append({
            "start": curr_turn["start"],
            "stop": curr_turn["stop"],
            "text": " ".join(curr_turn["texts"]),
        })

    return merged_turns


def _extract_turn_embedding(
    seg: np.ndarray,
    model,
    device: torch.device,
    num_layers: int,
    hidden_dim: int,
):

    if len(seg) < MIN_SAMPLES:
        seg = np.pad(seg, (0, MIN_SAMPLES - len(seg)), mode="constant", constant_values=0.0)

    chunks = []
    n = len(seg)
    if n <= CHUNK_SAMPLES:
        chunks.append(seg)
    else:
        start = 0
        while start < n:
            end = min(start + CHUNK_SAMPLES, n)
            next_start = start + STRIDE_SAMPLES
            if end < n and (n - next_start) < MIN_SAMPLES:
                end = n
            chunks.append(seg[start:end])
            if end >= n:
                break
            start = next_start

    num_chunks = len(chunks)
    half_overlap = OVERLAP_SAMPLES / 2.0

    sum_x = torch.zeros(hidden_dim, dtype=torch.float64)
    sum_x2 = torch.zeros(hidden_dim, dtype=torch.float64)
    layer_sum_x = torch.zeros(num_layers, hidden_dim, dtype=torch.float64)
    total_frames = 0

    with torch.no_grad():
        for chunk_idx, chunk in enumerate(chunks):
            chunk_arr = np.ascontiguousarray(chunk, dtype=np.float32)
            input_values = torch.from_numpy(chunk_arr).to(device=device).unsqueeze(0)
            outputs = model(input_values=input_values, output_hidden_states=True)

            transformer_states = torch.stack(outputs.hidden_states[1:], dim=0).squeeze(1)
            num_frames = transformer_states.size(1)
            if num_frames == 0:
                continue

            if num_chunks > 1:
                left_trim = int(round((half_overlap / len(chunk)) * num_frames)) if chunk_idx > 0 else 0
                right_trim = int(round((half_overlap / len(chunk)) * num_frames)) if chunk_idx < num_chunks - 1 else 0
                end_frame = num_frames - right_trim
                if left_trim < end_frame:
                    valid_layers = transformer_states[:, left_trim:end_frame, :]
                else:
                    valid_layers = transformer_states
            else:
                valid_layers = transformer_states

            if valid_layers.size(1) > 0:
                valid_f64 = valid_layers.double()
                mean_layer_frames = valid_f64.mean(dim=0)
                sum_x += mean_layer_frames.sum(dim=0).cpu()
                sum_x2 += mean_layer_frames.pow(2).sum(dim=0).cpu()
                layer_sum_x += valid_f64.sum(dim=1).cpu()
                total_frames += valid_layers.size(1)

    if total_frames == 0:
        raise RuntimeError("WavLM produced zero frames")

    mean = sum_x / float(total_frames)
    if total_frames > 1:
        std = torch.sqrt(((sum_x2 / float(total_frames)) - mean.pow(2)).clamp(min=0.0) + 1e-8)
    else:
        std = torch.zeros_like(mean)

    turn_vec = torch.nan_to_num(torch.cat([mean, std], dim=-1).float(), nan=0.0)
    layer_means = torch.nan_to_num(layer_sum_x / float(total_frames), nan=0.0)
    layer_means = layer_means.clamp(-65000.0, 65000.0).to(torch.float16)
    return turn_vec, layer_means


def extract_clean_wavlm_large_features(
    model_id: str = DEFAULT_MODEL_ID,
    overwrite: bool = False,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"E-DAIC dataset directory not found: {DATA_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading {model_id} (subject-level normalization + 24-layer WavLM)...")

    model = WavLMModel.from_pretrained(model_id).to(device)
    model.eval()

    num_layers = int(model.config.num_hidden_layers)
    hidden_dim = int(model.config.hidden_size)
    out_dim = hidden_dim * 2
    print(f"num_layers={num_layers} | hidden_dim={hidden_dim} | wavlm_turns_dim={out_dim}")

    folders = [d for d in os.listdir(DATA_DIR) if d.endswith("_P") and os.path.isdir(os.path.join(DATA_DIR, d))]
    folders.sort()
    print(f"Found {len(folders)} E-DAIC subject folders found; extracting turn-level 24-layer WavLM features...")

    success_count = 0
    for folder in tqdm(folders, desc="E-DAIC CP-DML Turn-Level Audio Extraction"):
        raw_pid = folder.split("_")[0]
        pid = _normalize_pid(raw_pid)
        folder_path = os.path.join(DATA_DIR, folder)
        wav_path = _find_audio_file(folder_path, raw_pid, pid)
        transcript_path = _find_transcript_file(folder_path, raw_pid, pid)
        save_path = os.path.join(OUTPUT_DIR, f"{pid}_wavlm.pth")

        if not overwrite and os.path.exists(save_path):
            cached = torch.load(save_path, map_location="cpu", weights_only=False)
            has_req = (
                isinstance(cached, dict)
                and "wavlm_turns" in cached
                and "wavlm_layer_means" in cached
                and "audio_valid" in cached
            )
            if has_req:
                success_count += 1
                continue

        if wav_path is None or transcript_path is None:
            print(f"Missing audio or transcript, skipping: {pid}")
            continue

        try:
            turns_meta = reconstruct_clinical_dialogue_turns(
                transcript_path,
                max_turn_duration=30.0,
                merge_gap_threshold=3.5,
            )
            if not turns_meta:
                continue

            wav_data = load_audio_16k_mono(wav_path, target_sr=TARGET_SR)
            total_samples_len = len(wav_data)


            valid_sample_chunks = []
            turn_specs = []
            for turn in turns_meta:
                start_sec = float(turn["start"])
                stop_sec = float(turn["stop"])
                if not (np.isfinite(start_sec) and np.isfinite(stop_sec)):
                    turn_specs.append(None)
                    continue

                start_idx = max(0, int(start_sec * TARGET_SR))
                stop_idx = min(total_samples_len, int(stop_sec * TARGET_SR))
                if stop_idx <= start_idx:
                    turn_specs.append(None)
                    continue

                valid_sample_chunks.append(wav_data[start_idx:stop_idx])
                turn_specs.append((start_idx, stop_idx))

            if len(valid_sample_chunks) > 0:
                all_valid_samples = np.concatenate(valid_sample_chunks).astype(np.float64)
            elif total_samples_len > 0:
                all_valid_samples = wav_data.astype(np.float64)
            else:
                all_valid_samples = np.zeros(1, dtype=np.float64)

            sub_mean = float(np.mean(all_valid_samples))
            sub_std = float(max(np.std(all_valid_samples), 1e-5))
            del valid_sample_chunks, all_valid_samples


            wav_data = ((wav_data.astype(np.float64) - sub_mean) / sub_std).astype(np.float32)
            wav_data = np.nan_to_num(wav_data, nan=0.0, posinf=0.0, neginf=0.0)


            turn_features = []
            turn_layer_means = []
            audio_valid = []

            for spec in turn_specs:
                if spec is None:
                    turn_features.append(torch.zeros(out_dim, dtype=torch.float32))
                    turn_layer_means.append(torch.zeros(num_layers, hidden_dim, dtype=torch.float16))
                    audio_valid.append(False)
                    continue

                start_idx, stop_idx = spec
                seg = wav_data[start_idx:stop_idx]
                if seg.size == 0:
                    turn_features.append(torch.zeros(out_dim, dtype=torch.float32))
                    turn_layer_means.append(torch.zeros(num_layers, hidden_dim, dtype=torch.float16))
                    audio_valid.append(False)
                    continue

                try:
                    emb, layer_means = _extract_turn_embedding(seg, model, device, num_layers, hidden_dim)
                    turn_features.append(emb)
                    turn_layer_means.append(layer_means)
                    audio_valid.append(True)
                except Exception as turn_err:
                    print(f"\nWarning: {pid} item {len(turn_features)} participant turns failed ({turn_err}), marked invalid.")
                    turn_features.append(torch.zeros(out_dim, dtype=torch.float32))
                    turn_layer_means.append(torch.zeros(num_layers, hidden_dim, dtype=torch.float16))
                    audio_valid.append(False)

            if len(turn_features) > 0:
                wavlm_turns = torch.nan_to_num(torch.stack(turn_features, dim=0), nan=0.0).to(torch.float32)
                wavlm_layer_means = torch.stack(turn_layer_means, dim=0).to(torch.float16)
                valid_tensor = torch.tensor(audio_valid, dtype=torch.bool)

                save_obj = {
                    "wavlm_turns": wavlm_turns,
                    "wavlm_layer_means": wavlm_layer_means,
                    "audio_valid": valid_tensor,
                }

                torch.save(save_obj, save_path)
                success_count += 1

            if device.type == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"\nError processing {pid} WavLM extraction error: {e}")

    print(f"\nFinished E-DAIC WavLM feature extraction. Processed {success_count} subjects: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Subject-standardized full-layer WavLM extraction for E-DAIC (CP-DML)"
    )
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="WavLM model ID or local directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cache files")
    args = parser.parse_args()
    extract_clean_wavlm_large_features(
        model_id=args.model_id,
        overwrite=args.overwrite,
    )
