import argparse
import os
import re
import wave
from typing import List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from tqdm import tqdm
from transformers import WavLMModel

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except ImportError:
    HAS_SOUNDFILE = False


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/CMDC"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "cmdc", "pt_cache_audio_wavlm_clean")

DEFAULT_MODEL_ID = "microsoft/wavlm-large"
NUM_QUESTIONS = 12
QUESTION_ORDER: Tuple[str, ...] = tuple(f"Q{q}" for q in range(1, NUM_QUESTIONS + 1))
TARGET_SR = 16000
MIN_SAMPLES = 400
CHUNK_SAMPLES = 20 * TARGET_SR
OVERLAP_SAMPLES = 2 * TARGET_SR
STRIDE_SAMPLES = CHUNK_SAMPLES - OVERLAP_SAMPLES


def _pid_sort_key(pid: str) -> Tuple[int, int, str]:
    m = re.match(r"^(HC|MDD)(\d+)$", str(pid).strip(), flags=re.IGNORECASE)
    if m:
        grp = 0 if m.group(1).upper() == "HC" else 1
        return (grp, int(m.group(2)), str(pid))
    return (2, 0, str(pid))


def discover_cmdc_subjects(dataset_root: str) -> List[Tuple[str, str]]:

    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"CMDC dataset directory not found: {dataset_root}")

    found: dict = {}
    for entry in sorted(os.listdir(dataset_root)):
        entry_path = os.path.join(dataset_root, entry)
        if not os.path.isdir(entry_path):
            continue
        if re.match(r"^(HC|MDD)\d+$", entry, flags=re.IGNORECASE):
            found[entry] = entry_path
        elif entry.lower().startswith("part"):
            for sub in sorted(os.listdir(entry_path)):
                sub_path = os.path.join(entry_path, sub)
                if os.path.isdir(sub_path) and re.match(r"^(HC|MDD)\d+$", sub, flags=re.IGNORECASE):
                    found[sub] = sub_path

    return [(pid, found[pid]) for pid in sorted(found.keys(), key=_pid_sort_key)]


def _find_question_file(sub_dir: str, q_name: str, ext: str) -> Optional[str]:

    for cand in (f"{q_name}.{ext}", f"{q_name}-.{ext}"):
        p = os.path.join(sub_dir, cand)
        if os.path.exists(p):
            return p
    return None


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
        if n_frames <= 0:
            return np.zeros(0, dtype=np.float32)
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


def _load_cmdc_turn_waveform(sub_dir: str, q_name: str) -> Optional[np.ndarray]:

    wav_path = _find_question_file(sub_dir, q_name, "wav")
    if wav_path is None:
        return None
    try:
        wav = load_audio_16k_mono(wav_path, target_sr=TARGET_SR)
    except Exception:
        return None
    if len(wav) == 0 or float(np.abs(wav).sum()) <= 1e-8:
        return None
    return wav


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
    dataset_root: str = DATASET_ROOT,
    output_dir: str = OUTPUT_DIR,
    model_id: str = DEFAULT_MODEL_ID,
    overwrite: bool = False,
):
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading {model_id} (subject-level waveform normalization + 24-layer WavLM)...")

    load_kwargs = {"local_files_only": True} if os.path.isdir(model_id) else {}
    model = WavLMModel.from_pretrained(model_id, **load_kwargs).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    num_layers = int(model.config.num_hidden_layers)
    hidden_dim = int(model.config.hidden_size)
    out_dim = hidden_dim * 2
    print(f"num_layers={num_layers} | hidden_dim={hidden_dim} | wavlm_turns_dim={out_dim}")

    subjects = discover_cmdc_subjects(dataset_root)
    print(f"Found {len(subjects)} CMDC subject folders found; extracting subject-normalized 12-turn WavLM features...")

    success_count = 0
    total_turns = 0
    valid_turns = 0

    for pid, sub_dir in tqdm(subjects, desc="CMDC Subject-Standardized WavLM Extraction"):
        save_path = os.path.join(output_dir, f"{pid}_wavlm.pth")

        if not overwrite and os.path.exists(save_path):
            cached = torch.load(save_path, map_location="cpu", weights_only=False)
            has_req = (
                isinstance(cached, dict)
                and "wavlm_turns" in cached
                and "wavlm_layer_means" in cached
                and "audio_valid" in cached
                and int(cached["wavlm_turns"].size(0)) == NUM_QUESTIONS
            )
            if has_req:
                c_valid = cached["audio_valid"].bool()
                total_turns += int(c_valid.numel())
                valid_turns += int(c_valid.sum().item())
                success_count += 1
                continue

        try:

            raw_turns: List[Optional[np.ndarray]] = [
                _load_cmdc_turn_waveform(sub_dir, q_name) for q_name in QUESTION_ORDER
            ]
            valid_chunks = [w for w in raw_turns if w is not None and len(w) > 0]
            if valid_chunks:
                all_valid_samples = np.concatenate(valid_chunks).astype(np.float64)
                sub_mean = float(np.mean(all_valid_samples))
                sub_std = float(max(np.std(all_valid_samples), 1e-5))
                del all_valid_samples
            else:
                sub_mean = 0.0
                sub_std = 1.0


            turn_features = []
            turn_layer_means = []
            audio_valid = []

            for q_idx, seg_raw in enumerate(raw_turns):
                if seg_raw is None or len(seg_raw) == 0:
                    turn_features.append(torch.zeros(out_dim, dtype=torch.float32))
                    turn_layer_means.append(torch.zeros(num_layers, hidden_dim, dtype=torch.float16))
                    audio_valid.append(False)
                    continue

                seg = ((seg_raw.astype(np.float64) - sub_mean) / sub_std).astype(np.float32)
                seg = np.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)

                try:
                    emb, layer_means = _extract_turn_embedding(seg, model, device, num_layers, hidden_dim)
                    turn_features.append(emb)
                    turn_layer_means.append(layer_means)
                    audio_valid.append(True)
                except Exception as turn_err:
                    print(f"\nWarning: {pid} {QUESTION_ORDER[q_idx]} audio extraction failed ({turn_err}), marked invalid.")
                    turn_features.append(torch.zeros(out_dim, dtype=torch.float32))
                    turn_layer_means.append(torch.zeros(num_layers, hidden_dim, dtype=torch.float16))
                    audio_valid.append(False)

            wavlm_turns = torch.nan_to_num(torch.stack(turn_features, dim=0), nan=0.0).to(torch.float32)
            wavlm_layer_means = torch.stack(turn_layer_means, dim=0).to(torch.float16)
            valid_tensor = torch.tensor(audio_valid, dtype=torch.bool)
            wavlm_turns[~valid_tensor] = 0.0
            wavlm_layer_means[~valid_tensor] = 0.0

            save_obj = {
                "pid": pid,
                "wavlm_turns": wavlm_turns,
                "wavlm_layer_means": wavlm_layer_means,
                "audio_valid": valid_tensor,
                "question_order": list(QUESTION_ORDER),
            }
            torch.save(save_obj, save_path)

            total_turns += int(valid_tensor.numel())
            valid_turns += int(valid_tensor.sum().item())
            success_count += 1

            if device.type == "cuda":
                torch.cuda.empty_cache()

        except Exception as e:
            print(f"\nError processing {pid} WavLM extraction error: {e}")

    valid_rate = (100.0 * valid_turns / total_turns) if total_turns > 0 else 0.0
    print(
        f"\nFinished CMDC WavLM feature extraction. Processed {success_count} subjects: {OUTPUT_DIR}\n"
        f"Valid audio turns: {valid_turns}/{total_turns} ({valid_rate:.2f}%)"
    )
    assert valid_turns > 0, f"No valid audio turns found (valid_turns=0, total_turns={total_turns})！"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Subject-standardized full-layer WavLM extraction for CMDC (CP-DML)"
    )
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="CMDC dataset root directory")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR, help="Output audio cache directory")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="WavLM model ID or local directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cache files")
    args = parser.parse_args()
    extract_clean_wavlm_large_features(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        model_id=args.model_id,
        overwrite=args.overwrite,
    )
