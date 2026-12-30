import argparse
import os
import re
from typing import Dict, List, Optional, Tuple


os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/E-DAIC"
DATA_DIR = os.path.join(DATASET_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "e_daic", "pt_cache_text_clean")
DEFAULT_MODEL_CACHE_DIR = os.path.join(PROJECT_ROOT, "pretrained_models")

DEFAULT_MODEL_ID = "BAAI/bge-m3"
SLIDING_WINDOW_SIZE = 256
SLIDING_WINDOW_STRIDE = 128


def _normalize_pid(raw_pid) -> str:
    s = str(raw_pid).strip()
    try:
        return str(int(float(s)))
    except (ValueError, TypeError):
        return s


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


def _build_modelscope_candidates(model_id: str) -> list:

    if "/" not in model_id:
        return [
            f"BAAI/{model_id}",
            f"AI-ModelScope/{model_id}",
            f"FacebookAI/{model_id}",
            model_id,
        ]
    candidates = [model_id]
    repo_name = model_id.split("/", 1)[1]
    for ns in ("BAAI", "AI-ModelScope"):
        alias = f"{ns}/{repo_name}"
        if alias not in candidates:
            candidates.append(alias)
    return candidates


def resolve_model_path(model_id: str, source: str, model_cache_dir: str) -> str:

    if os.path.isdir(model_id):
        print(f"Loading local model directory offline: {model_id}")
        return model_id

    if source == "modelscope":
        try:
            from modelscope import snapshot_download
        except ImportError:
            try:
                from modelscope.hub.snapshot_download import snapshot_download
            except ImportError as exc:
                raise ImportError(
                    "modelscope is not installed. Run pip install -U modelscope, "
                    "or pass a local model directory via --model_id /path/to/model."
                ) from exc

        os.makedirs(model_cache_dir, exist_ok=True)
        candidates = _build_modelscope_candidates(model_id)
        last_err = None

        for cand in candidates:
            print(f"Downloading/checking ModelScope cache: {cand} -> {model_cache_dir}")
            try:
                try:
                    local_model_dir = snapshot_download(
                        cand,
                        cache_dir=model_cache_dir,
                        ignore_file_pattern=["*.onnx", "*.onnx_data", "onnx/*", "imgs/*"],
                    )
                except (re.error, TypeError):
                    local_model_dir = snapshot_download(cand, cache_dir=model_cache_dir)

                print(f"Model ready ({cand}): {local_model_dir}")
                return local_model_dir
            except Exception as err:
                last_err = err
                print(f"ModelScope repo {cand} fetch failed: {err}")

        raise RuntimeError(
            f"Failed to download model from ModelScope: '{model_id}' (tried repos: {candidates}）。\n"
            f"Last error: {last_err}\n"
            f"Suggestions:\n"
            f"  1. Use HuggingFace source: --source hf --model_id {model_id}\n"
            f"  2. Pass an explicit ModelScope repo id (e.g., BAAI/bge-m3)\n"
            f"  3. Download locally and pass --model_id /path/to/local_model"
        ) from last_err

    return model_id


def _get_special_token_affixes(tokenizer) -> Tuple[List[int], List[int]]:

    probe_word = "hello"
    raw = list(tokenizer.encode(probe_word, add_special_tokens=False))
    full = list(tokenizer.encode(probe_word, add_special_tokens=True))

    if raw and len(full) >= len(raw):
        for start in range(len(full) - len(raw) + 1):
            if full[start : start + len(raw)] == raw:
                prefix_ids = [int(x) for x in full[:start]]
                suffix_ids = [int(x) for x in full[start + len(raw) :]]
                return prefix_ids, suffix_ids

    prefix_id = getattr(tokenizer, "bos_token_id", None)
    if prefix_id is None:
        prefix_id = getattr(tokenizer, "cls_token_id", None)

    suffix_id = getattr(tokenizer, "eos_token_id", None)
    if suffix_id is None:
        suffix_id = getattr(tokenizer, "sep_token_id", None)

    prefix_ids = [int(prefix_id)] if prefix_id is not None else []
    suffix_ids = [int(suffix_id)] if suffix_id is not None else []
    return prefix_ids, suffix_ids


def mean_pooling(model_output, attention_mask: torch.Tensor) -> torch.Tensor:

    token_embeddings = model_output.last_hidden_state.float()
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def pool_embeddings(model_output, attention_mask: torch.Tensor, is_bge: bool) -> torch.Tensor:

    if is_bge:
        return model_output.last_hidden_state[:, 0].float()
    return mean_pooling(model_output, attention_mask)


def encode_text(
    text: str,
    tokenizer,
    model,
    device: torch.device,
    use_direct_encoding: bool,
    direct_max_length: int,
    is_bge: bool,
    prefix_ids: Optional[List[int]] = None,
    suffix_ids: Optional[List[int]] = None,
    window_size: int = SLIDING_WINDOW_SIZE,
    stride: int = SLIDING_WINDOW_STRIDE,
) -> torch.Tensor:

    if use_direct_encoding:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=direct_max_length,
        ).to(device)
        outputs = model(**inputs)
        emb = pool_embeddings(outputs, inputs["attention_mask"], is_bge=is_bge)
        if is_bge:
            emb = F.normalize(emb, p=2, dim=-1)
        return emb.squeeze(0)

    if prefix_ids is None or suffix_ids is None:
        prefix_ids, suffix_ids = _get_special_token_affixes(tokenizer)

    num_special = len(prefix_ids) + len(suffix_ids)
    chunk_body_len = max(1, window_size - num_special)

    raw_ids = list(tokenizer.encode(text, add_special_tokens=False))
    if len(raw_ids) == 0:
        raise ValueError("Empty token sequence")

    if len(raw_ids) <= chunk_body_len:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=window_size,
        ).to(device)
        outputs = model(**inputs)
        emb = pool_embeddings(outputs, inputs["attention_mask"], is_bge=is_bge)
        if is_bge:
            emb = F.normalize(emb, p=2, dim=-1)
        return emb.squeeze(0)

    step = min(stride, chunk_body_len)
    chunks = []
    start = 0
    while start < len(raw_ids):
        end = start + chunk_body_len
        chunks.append(raw_ids[start:end])
        if end >= len(raw_ids):
            break
        start += step

    chunk_id_lists = [prefix_ids + list(c) + suffix_ids for c in chunks]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    max_chunk_len = max(len(c) for c in chunk_id_lists)

    input_ids_batch = []
    attention_mask_batch = []
    valid_token_counts = []
    for c in chunk_id_lists:
        pad_len = max_chunk_len - len(c)
        input_ids_batch.append(c + [pad_id] * pad_len)
        attention_mask_batch.append([1] * len(c) + [0] * pad_len)
        valid_token_counts.append(len(c))

    inputs = {
        "input_ids": torch.tensor(input_ids_batch, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long, device=device),
    }
    outputs = model(**inputs)
    chunk_embs = pool_embeddings(outputs, inputs["attention_mask"], is_bge=is_bge)
    weights = torch.tensor(valid_token_counts, dtype=chunk_embs.dtype, device=device).unsqueeze(-1)
    weighted_emb = (chunk_embs * weights).sum(dim=0, keepdim=True) / weights.sum(dim=0, keepdim=True).clamp(min=1e-9)

    if is_bge:
        emb = F.normalize(weighted_emb, p=2, dim=-1)
    else:
        emb = weighted_emb
    return emb.squeeze(0)


def extract_text_features(
    model_id: str = DEFAULT_MODEL_ID,
    overwrite: bool = False,
    source: str = "modelscope",
    model_cache_dir: str = DEFAULT_MODEL_CACHE_DIR,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"E-DAIC dataset directory not found: {DATA_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Loading multilingual text encoder {model_id} (source={source})...")

    model_path = resolve_model_path(
        model_id=model_id,
        source=source,
        model_cache_dir=model_cache_dir,
    )
    load_kwargs = {"local_files_only": True} if os.path.isdir(model_path) else {}

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, **load_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, **load_kwargs)

    model = AutoModel.from_pretrained(model_path, **load_kwargs).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    hidden_dim = int(model.config.hidden_size)
    is_bge = (
        "bge" in model_id.lower()
        or "bge" in os.path.basename(model_path.rstrip("/\\")).lower()
    )

    prefix_ids, suffix_ids = _get_special_token_affixes(tokenizer)

    max_pos_len = getattr(model.config, "max_position_embeddings", None)
    if max_pos_len is None or max_pos_len <= 0:
        max_pos_len = tokenizer.model_max_length if tokenizer.model_max_length < 1_000_000 else 512

    use_direct_encoding = max_pos_len >= 4096
    direct_max_length = min(4096, tokenizer.model_max_length) if use_direct_encoding else SLIDING_WINDOW_SIZE

    mode_desc = (
        f"Single-pass encoding (max_length={direct_max_length})"
        if use_direct_encoding
        else f"Non-truncating sliding-window encoding (window={SLIDING_WINDOW_SIZE}, stride={SLIDING_WINDOW_STRIDE})"
    )
    pool_desc = "CLS + L2-norm" if is_bge else "Mean-Pooling"
    print(
        f"hidden_dim={hidden_dim} | max_position_embeddings={max_pos_len} "
        f"| special_affixes=({prefix_ids}, {suffix_ids}) | pooling={pool_desc} | {mode_desc}"
    )


    probe_cases = [
        ("short_en_probe", "I feel fine today."),
        ("short_zh_probe", "I have been feeling tired lately and have lost interest in things."),
        ("long_probe", "I feel fine today. " * 120),
    ]
    with torch.no_grad():
        for probe_name, probe_text in probe_cases:
            probe_emb = encode_text(
                text=probe_text,
                tokenizer=tokenizer,
                model=model,
                device=device,
                use_direct_encoding=use_direct_encoding,
                direct_max_length=direct_max_length,
                is_bge=is_bge,
                prefix_ids=prefix_ids,
                suffix_ids=suffix_ids,
            )
            assert probe_emb.ndim == 1 and probe_emb.size(0) == hidden_dim, (
                f"{probe_name} invalid output dimension: {tuple(probe_emb.shape)} vs ({hidden_dim},)"
            )
            assert torch.isfinite(probe_emb).all(), f"{probe_name} output contains NaN/Inf."
            probe_norm = float(torch.linalg.norm(probe_emb.float()).item())
            assert probe_norm > 1e-4, f"{probe_name} near-zero output norm: L2_norm={probe_norm:.3e}"
            print(f"Startup probe [{probe_name}] passed: shape={tuple(probe_emb.shape)}, L2_norm={probe_norm:.4f}")

    folders = [d for d in os.listdir(DATA_DIR) if d.endswith("_P") and os.path.isdir(os.path.join(DATA_DIR, d))]
    folders.sort()
    print(f"Found {len(folders)} E-DAIC subject folders found; extracting participant-only BGE-M3 text features...")

    success_count = 0
    total_turns = 0
    valid_turns = 0
    valid_norm_sum = 0.0

    for folder in tqdm(folders, desc="E-DAIC CP-DML Participant-Only Text Extraction"):
        raw_pid = folder.split("_")[0]
        pid = _normalize_pid(raw_pid)
        folder_path = os.path.join(DATA_DIR, folder)
        transcript_path = _find_transcript_file(folder_path, raw_pid, pid)
        save_path = os.path.join(OUTPUT_DIR, f"{pid}_text.pth")

        if not overwrite and os.path.exists(save_path):
            cached = torch.load(save_path, map_location="cpu", weights_only=False)
            has_req = isinstance(cached, dict) and "text_turns" in cached and "text_valid" in cached
            if has_req:
                c_turns = cached["text_turns"]
                c_valid = cached["text_valid"].bool()
                total_turns += int(c_valid.numel())
                n_v = int(c_valid.sum().item())
                valid_turns += n_v
                if n_v > 0:
                    valid_norm_sum += float(torch.linalg.norm(c_turns[c_valid].float(), dim=-1).sum().item())
                success_count += 1
                continue

        if transcript_path is None:
            continue

        try:
            turns_meta = reconstruct_clinical_dialogue_turns(
                transcript_path,
                max_turn_duration=30.0,
                merge_gap_threshold=3.5,
            )
            if not turns_meta:
                continue

            turn_embeddings: List[torch.Tensor] = []
            text_valid: List[bool] = []

            with torch.no_grad():
                for turn in turns_meta:
                    raw_text = str(turn["text"]).strip()
                    if not raw_text or raw_text.lower() == "nan":
                        turn_embeddings.append(torch.zeros(hidden_dim, dtype=torch.float32))
                        text_valid.append(False)
                        continue

                    try:
                        emb = encode_text(
                            text=raw_text,
                            tokenizer=tokenizer,
                            model=model,
                            device=device,
                            use_direct_encoding=use_direct_encoding,
                            direct_max_length=direct_max_length,
                            is_bge=is_bge,
                            prefix_ids=prefix_ids,
                            suffix_ids=suffix_ids,
                        )
                        emb = torch.nan_to_num(emb.cpu().to(torch.float32), nan=0.0)
                        turn_embeddings.append(emb)
                        text_valid.append(True)
                    except Exception as turn_err:
                        print(f"\nWarning: {pid} item {len(turn_embeddings)} text turns failed ({turn_err}), marked invalid.")
                        turn_embeddings.append(torch.zeros(hidden_dim, dtype=torch.float32))
                        text_valid.append(False)

            if len(turn_embeddings) > 0:
                full_text_tensor = torch.stack(turn_embeddings, dim=0).to(torch.float32)
                valid_tensor = torch.tensor(text_valid, dtype=torch.bool)

                total_turns += int(valid_tensor.numel())
                n_v = int(valid_tensor.sum().item())
                valid_turns += n_v
                if n_v > 0:
                    valid_norm_sum += float(
                        torch.linalg.norm(full_text_tensor[valid_tensor].float(), dim=-1).sum().item()
                    )

                save_obj = {
                    "text_turns": full_text_tensor,
                    "text_valid": valid_tensor,
                    "model_id": model_id,
                }

                torch.save(save_obj, save_path)
                success_count += 1

        except Exception as e:
            print(f"\nError processing {pid} text extraction error: {e}")

    valid_rate = (100.0 * valid_turns / total_turns) if total_turns > 0 else 0.0
    avg_l2_norm = (valid_norm_sum / valid_turns) if valid_turns > 0 else 0.0
    print(
        f"\nFinished E-DAIC text feature extraction. Processed {success_count} subjects: {OUTPUT_DIR}\n"
        f"Summary: valid_turns={valid_turns}/{total_turns} ({valid_rate:.2f}%) | "
        f"mean valid L2 norm={avg_l2_norm:.4f}"
    )
    assert valid_turns > 0, (
        f"No valid text turns found (valid_turns=0, total_turns={total_turns})！"
        f"Re-run with --overwrite to regenerate stale caches."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cross-lingual Participant-Only BGE-M3 extraction for E-DAIC (CP-DML)"
    )
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="Model ID or local model directory path")
    parser.add_argument(
        "--source",
        type=str,
        default="modelscope",
        choices=["modelscope", "hf"],
        help="Model download source (default: modelscope)",
    )
    parser.add_argument(
        "--model_cache_dir",
        type=str,
        default=DEFAULT_MODEL_CACHE_DIR,
        help="Local cache directory for ModelScope models",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing text cache files")
    args = parser.parse_args()
    extract_text_features(
        model_id=args.model_id,
        overwrite=args.overwrite,
        source=args.source,
        model_cache_dir=args.model_cache_dir,
    )
