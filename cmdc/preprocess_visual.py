import argparse
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = "./raw_data/CMDC"
CACHE_ROOT = os.path.join(PROJECT_ROOT, "data", "cmdc")

DEFAULT_AUDIO_DIR = os.path.join(CACHE_ROOT, "pt_cache_audio_wavlm_clean")
DEFAULT_TEXT_DIR = os.path.join(CACHE_ROOT, "pt_cache_text_clean")
DEFAULT_OUTPUT_DIR = os.path.join(CACHE_ROOT, "pt_cache_turns_clean")

NUM_QUESTIONS = 12
QUESTION_ORDER: Tuple[str, ...] = tuple(f"Q{q}" for q in range(1, NUM_QUESTIONS + 1))

POSE_COLS_210 = ["pose_Tx", "pose_Ty", "pose_Tz", "pose_Rx", "pose_Ry", "pose_Rz"]
POSE_COLS_CLNF = ["Tx", "Ty", "Tz", "Rx", "Ry", "Rz"]
GAZE_COLS_210 = [
    "gaze_0_x", "gaze_0_y", "gaze_0_z", "gaze_1_x", "gaze_1_y", "gaze_1_z",
    "gaze_angle_x", "gaze_angle_y",
]
GAZE_COLS_CLNF = [
    "x_0", "y_0", "z_0", "x_1", "y_1", "z_1",
    "x_h0", "y_h0", "z_h0", "x_h1", "y_h1", "z_h1",
]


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


def _find_meta_file(dataset_root: str, filename: str) -> Optional[str]:
    direct_candidates = [
        os.path.join(dataset_root, filename),
        os.path.join(dataset_root, "part8", filename),
    ]
    for p in direct_candidates:
        if os.path.exists(p):
            return p
    for root, _, files in os.walk(dataset_root):
        if filename in files:
            return os.path.join(root, filename)
    return None


def _col_ref_to_idx(ref: str) -> int:
    m = re.match(r"^([A-Za-z]+)", str(ref).strip())
    if not m:
        return 0
    col_idx = 0
    for ch in m.group(1).upper():
        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, col_idx - 1)


def _read_xlsx_rows_stdlib(xlsx_path: str) -> List[List[str]]:

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                    shared_strings.append(txt)

        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in zf.namelist():
            sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            if not sheets:
                return []
            sheet_name = sheets[0]

        sheet_root = ET.fromstring(zf.read(sheet_name))
        rows_out: List[List[str]] = []
        for r_node in sheet_root.iter():
            if not (r_node.tag.endswith("}row") or r_node.tag == "row"):
                continue
            cell_map: Dict[int, str] = {}
            max_col = -1
            for c_node in list(r_node):
                if not (c_node.tag.endswith("}c") or c_node.tag == "c"):
                    continue
                ref = c_node.attrib.get("r", "")
                c_idx = _col_ref_to_idx(ref) if ref else (max_col + 1)
                max_col = max(max_col, c_idx)
                c_type = c_node.attrib.get("t", "")

                val = ""
                if c_type == "inlineStr":
                    val = "".join(t.text or "" for t in c_node.iter() if t.tag.endswith("}t") or t.tag == "t")
                else:
                    v_node = None
                    for child in list(c_node):
                        if child.tag.endswith("}v") or child.tag == "v":
                            v_node = child
                            break
                    if v_node is not None and v_node.text is not None:
                        raw_v = v_node.text
                        if c_type == "s":
                            s_idx = int(float(raw_v))
                            val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else raw_v
                        else:
                            val = raw_v
                cell_map[c_idx] = str(val).strip()

            if max_col >= 0:
                row_vals = [cell_map.get(i, "") for i in range(max_col + 1)]
                rows_out.append(row_vals)
        return rows_out


def _read_xlsx_rows(xlsx_path: str) -> List[List[str]]:
    try:
        df = pd.read_excel(xlsx_path, header=None, dtype=str).fillna("")
        return [[str(v).strip() for v in row] for row in df.values.tolist()]
    except Exception:
        return _read_xlsx_rows_stdlib(xlsx_path)


def load_subject_info(dataset_root: str) -> Dict[str, dict]:

    info_path = _find_meta_file(dataset_root, "SubjectInfo.xlsx")
    if info_path is None:
        raise FileNotFoundError(f"Not found in {dataset_root} does not contain SubjectInfo.xlsx")

    rows = _read_xlsx_rows(info_path)
    if len(rows) < 2:
        raise RuntimeError(f"SubjectInfo.xlsx is empty or malformed: {info_path}")

    header = [str(h).strip() for h in rows[0]]
    col_map = {h.lower(): idx for idx, h in enumerate(header) if h}

    id_idx = col_map.get("id", 0)
    mdd_idx = col_map.get("mdd", 3)
    phq_idx = col_map.get("phqtotal", 5)

    meta: Dict[str, dict] = {}
    for row in rows[1:]:
        if len(row) <= max(id_idx, phq_idx):
            continue
        raw_pid = str(row[id_idx]).strip()
        if not raw_pid:
            continue

        pid = raw_pid

        if pid in meta and pid == "MDD20" and "MDD21" not in meta:
            print("Detected duplicate SubjectInfo.xlsx key 'MDD20' (row 74, between MDD20 and MDD22); mapped to 'MDD21'.")
            pid = "MDD21"

        phq_raw = str(row[phq_idx]).strip()
        if not phq_raw:
            raise ValueError(f"SubjectInfo.xlsx subject {pid} is missing PHQtotal score.")
        phq9_val = float(phq_raw)

        mdd_raw = str(row[mdd_idx]).strip() if len(row) > mdd_idx else ""
        if mdd_raw:
            mdd_bin = 1.0 if float(mdd_raw) >= 0.5 else 0.0
        else:
            mdd_bin = 1.0 if pid.upper().startswith("MDD") else 0.0

        meta[pid] = {
            "pid": pid,
            "phq9": phq9_val,
            "mdd_binary": mdd_bin,
        }

    return meta


def _parse_index_ranges(spec: str) -> List[int]:

    nums: List[int] = []
    if not spec:
        return nums
    for part in re.split(r"[&,，]+", str(spec)):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if lo <= hi:
                nums.extend(range(lo, hi + 1))
        else:
            m_single = re.match(r"^(\d+)$", part)
            if m_single:
                nums.append(int(m_single.group(1)))
    return nums


def load_official_test_folds(dataset_root: str) -> Dict[str, List[int]]:

    split_path = _find_meta_file(dataset_root, "5FoldSplitInfo.xlsx")
    if split_path is None:
        return {}

    rows = _read_xlsx_rows(split_path)
    out: Dict[str, List[int]] = {}
    in_all_subject_block = False

    for row in rows:
        col0 = str(row[0]).strip() if len(row) > 0 else ""
        low0 = col0.lower()
        if "all subjects" in low0:
            in_all_subject_block = True
            continue
        if "45 subjects" in low0 or "with video" in low0:
            if in_all_subject_block:
                break
            continue

        m_fold = re.match(r"^fold\s*(\d+)$", low0)
        if in_all_subject_block and m_fold:
            fold_id = int(m_fold.group(1))
            test_mdd_spec = row[3] if len(row) > 3 else ""
            test_hc_spec = row[4] if len(row) > 4 else ""
            for idx_num in _parse_index_ranges(test_mdd_spec):
                pid = f"MDD{idx_num:02d}"
                out.setdefault(pid, [])
                if fold_id not in out[pid]:
                    out[pid].append(fold_id)
            for idx_num in _parse_index_ranges(test_hc_spec):
                pid = f"HC{idx_num:02d}"
                out.setdefault(pid, [])
                if fold_id not in out[pid]:
                    out[pid].append(fold_id)

    return out


def _find_question_file(sub_dir: str, q_name: str, ext: str) -> Optional[str]:
    for cand in (f"{q_name}.{ext}", f"{q_name}-.{ext}"):
        p = os.path.join(sub_dir, cand)
        if os.path.exists(p):
            return p
    return None


def _extract_valid_columns(
    df: pd.DataFrame,
    success_np: np.ndarray,
    target_dim: int,
    cols: Optional[List[str]] = None,
    fixed_order_cols: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, bool]:
    valid_df = df.iloc[success_np]
    n_valid = int(len(valid_df))
    if n_valid == 0:
        return torch.zeros(1, target_dim, dtype=torch.float32), False

    if fixed_order_cols is not None:
        feat_np = np.zeros((n_valid, target_dim), dtype=np.float32)
        found_any = False
        for idx, col_name in enumerate(fixed_order_cols[:target_dim]):
            if col_name in valid_df.columns:
                feat_np[:, idx] = (
                    pd.to_numeric(valid_df[col_name], errors="coerce")
                    .fillna(0.0)
                    .values.astype(np.float32)
                )
                found_any = True
        if not found_any:
            return torch.zeros(1, target_dim, dtype=torch.float32), False
    else:
        valid_cols = cols or []
        if len(valid_cols) == 0:
            return torch.zeros(1, target_dim, dtype=torch.float32), False
        raw_np = (
            valid_df[valid_cols[:target_dim]]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .values.astype(np.float32)
        )
        if raw_np.shape[1] < target_dim:
            feat_np = np.zeros((n_valid, target_dim), dtype=np.float32)
            feat_np[:, :raw_np.shape[1]] = raw_np
        else:
            feat_np = raw_np

    feat_np = np.nan_to_num(feat_np, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.abs(feat_np).sum()) <= 1e-8:
        return torch.zeros(1, target_dim, dtype=torch.float32), False
    return torch.from_numpy(feat_np), True


def load_cmdc_openface_question_csv(
    csv_path: Optional[str],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:

    zero_au = torch.zeros(1, 20, dtype=torch.float32)
    zero_pose = torch.zeros(1, 6, dtype=torch.float32)
    zero_gaze = torch.zeros(1, 12, dtype=torch.float32)

    if not csv_path or not os.path.exists(csv_path):
        return zero_au, zero_pose, zero_gaze, False

    try:
        df = pd.read_csv(csv_path, sep=r",\s*", engine="python")
        if len(df) == 0:
            return zero_au, zero_pose, zero_gaze, False
        df.columns = [str(c).strip() for c in df.columns]

        if "success" in df.columns:
            success_np = pd.to_numeric(df["success"], errors="coerce").fillna(0.0).values == 1.0
        else:
            success_np = np.ones(len(df), dtype=bool)

        if not bool(success_np.any()):
            return zero_au, zero_pose, zero_gaze, False

        au_r_cols = [c for c in df.columns if c.startswith("AU") and c.endswith("_r")]
        au_c_cols = [c for c in df.columns if c.startswith("AU") and c.endswith("_c")]
        au_cols = au_r_cols if len(au_r_cols) > 0 else (au_c_cols if len(au_c_cols) > 0 else [c for c in df.columns if c.startswith("AU")])

        pose_cols = POSE_COLS_210 if any(c in df.columns for c in POSE_COLS_210) else POSE_COLS_CLNF
        gaze_cols = GAZE_COLS_210 if any(c in df.columns for c in GAZE_COLS_210[:6]) else GAZE_COLS_CLNF

        au_t, au_ok = _extract_valid_columns(df, success_np, 20, cols=au_cols)
        pose_t, pose_ok = _extract_valid_columns(df, success_np, 6, fixed_order_cols=pose_cols)
        gaze_t, gaze_ok = _extract_valid_columns(df, success_np, 12, fixed_order_cols=gaze_cols)

        v_ok = bool(au_ok or pose_ok or gaze_ok)
        if not v_ok:
            return zero_au, zero_pose, zero_gaze, False
        return au_t, pose_t, gaze_t, True
    except Exception as e:
        print(f"Failed to parse CMDC OpenFace CSV ({csv_path}): {e}")
        return zero_au, zero_pose, zero_gaze, False


def preprocess_visual_and_build_turns(
    dataset_root: str = DATASET_ROOT,
    audio_dir: str = DEFAULT_AUDIO_DIR,
    text_dir: str = DEFAULT_TEXT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
):
    if not os.path.isdir(audio_dir) or not any(f.endswith("_wavlm.pth") for f in os.listdir(audio_dir)):
        raise FileNotFoundError(
            f"CMDC audio cache not found or empty: {audio_dir}\n"
            f"Run cmdc/preprocess_audio.py first or pass --audio_dir."
        )
    if not os.path.isdir(text_dir) or not any(f.endswith("_text.pth") for f in os.listdir(text_dir)):
        raise FileNotFoundError(
            f"CMDC text cache not found or empty: {text_dir}\n"
            f"Run cmdc/preprocess_text.py first or pass --text_dir."
        )

    os.makedirs(output_dir, exist_ok=True)
    subjects = discover_cmdc_subjects(dataset_root)
    subject_info = load_subject_info(dataset_root)
    official_folds_map = load_official_test_folds(dataset_root)

    print("=" * 68)
    print("Building CMDC 12-turn aligned multimodal cache (preserving subjects without video)...")
    print(f"   Subjects: {len(subjects)}")
    print(f"   Audio cache dir: {audio_dir}")
    print(f"   Text  cache dir: {text_dir}")
    print(f"   Output cache dir: {output_dir}")
    print("=" * 68)

    success_count = 0
    has_vis_count = 0
    no_vis_count = 0

    for pid, sub_dir in tqdm(subjects, desc="CMDC Turn Cache Assembly"):
        if pid not in subject_info:
            raise KeyError(f"SubjectInfo.xlsx missing subject {pid} metadata record.")

        wavlm_path = os.path.join(audio_dir, f"{pid}_wavlm.pth")
        text_path = os.path.join(text_dir, f"{pid}_text.pth")
        if not os.path.exists(wavlm_path) or not os.path.exists(text_path):
            print(f"Warning: {pid} missing audio or text cache, skipping.")
            continue

        wavlm_obj = torch.load(wavlm_path, map_location="cpu", weights_only=False)
        for key in ("wavlm_turns", "wavlm_layer_means", "audio_valid"):
            if key not in wavlm_obj:
                raise RuntimeError(f"{wavlm_path} missing required field {key}; re-run cmdc/preprocess_audio.py.")
        wavlm_turns = torch.nan_to_num(wavlm_obj["wavlm_turns"].float(), nan=0.0)
        wavlm_layer_means = (
            torch.nan_to_num(wavlm_obj["wavlm_layer_means"].float(), nan=0.0)
            .clamp(-65000.0, 65000.0)
            .to(torch.float16)
        )
        audio_valid_src = wavlm_obj["audio_valid"].bool().view(-1)
        audio_dim = int(wavlm_turns.size(1))
        num_audio_layers = int(wavlm_layer_means.size(1))
        layer_hidden_dim = int(wavlm_layer_means.size(2))

        text_obj = torch.load(text_path, map_location="cpu", weights_only=False)
        for key in ("text_turns", "text_valid"):
            if key not in text_obj:
                raise RuntimeError(f"{text_path} missing required field {key}; re-run cmdc/preprocess_text.py.")
        text_turns = torch.nan_to_num(text_obj["text_turns"].float(), nan=0.0)
        text_valid_src = text_obj["text_valid"].bool().view(-1)
        text_dim = int(text_turns.size(1))

        turn_text_list = []
        turn_wavlm_list = []
        turn_layer_means_list = []
        turn_au_list = []
        turn_pose_list = []
        turn_gaze_list = []

        text_valid_list = []
        audio_valid_list = []
        visual_valid_list = []

        for q_idx, q_name in enumerate(QUESTION_ORDER):
            if q_idx < text_turns.size(0) and q_idx < text_valid_src.numel():
                t_ok = bool(text_valid_src[q_idx].item())
                text_chunk = text_turns[q_idx] if t_ok else torch.zeros(text_dim, dtype=torch.float32)
            else:
                t_ok = False
                text_chunk = torch.zeros(text_dim, dtype=torch.float32)

            if q_idx < wavlm_turns.size(0) and q_idx < audio_valid_src.numel():
                a_ok = bool(audio_valid_src[q_idx].item())
                wavlm_chunk = wavlm_turns[q_idx] if a_ok else torch.zeros(audio_dim, dtype=torch.float32)
                layer_chunk = (
                    wavlm_layer_means[q_idx]
                    if a_ok
                    else torch.zeros(num_audio_layers, layer_hidden_dim, dtype=torch.float16)
                )
            else:
                a_ok = False
                wavlm_chunk = torch.zeros(audio_dim, dtype=torch.float32)
                layer_chunk = torch.zeros(num_audio_layers, layer_hidden_dim, dtype=torch.float16)

            csv_path = _find_question_file(sub_dir, q_name, "csv")
            au_chunk, pose_chunk, gaze_chunk, v_ok = load_cmdc_openface_question_csv(csv_path)

            turn_text_list.append(text_chunk)
            turn_wavlm_list.append(wavlm_chunk)
            turn_layer_means_list.append(layer_chunk)
            turn_au_list.append(au_chunk)
            turn_pose_list.append(pose_chunk)
            turn_gaze_list.append(gaze_chunk)

            text_valid_list.append(t_ok)
            audio_valid_list.append(a_ok)
            visual_valid_list.append(v_ok)

        has_visual = bool(any(visual_valid_list))
        if has_visual:
            has_vis_count += 1
        else:
            no_vis_count += 1

        meta = subject_info[pid]
        phq9_val = float(meta["phq9"])
        mdd_bin = float(meta["mdd_binary"])
        official_test_folds = official_folds_map.get(pid, [])
        official_fold = int(official_test_folds[0]) if official_test_folds else -1

        turn_dict = {
            "pid": pid,
            "label": torch.tensor(phq9_val, dtype=torch.float32),
            "phq9": torch.tensor(phq9_val, dtype=torch.float32),
            "mdd_binary": torch.tensor(mdd_bin, dtype=torch.float32),
            "has_visual": has_visual,
            "official_fold": official_fold,
            "official_test_folds": official_test_folds,
            "num_turns": NUM_QUESTIONS,
            "question_order": list(QUESTION_ORDER),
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

        save_path = os.path.join(output_dir, f"{pid}_turns.pth")
        torch.save(turn_dict, save_path)
        success_count += 1

    print(
        f"\nFinished CMDC multimodal turn cache. Processed {success_count} subjects: {output_dir}\n"
        f"   Complete trimodal (has_visual=True): {has_vis_count} | Missing visual stream (has_visual=False): {no_vis_count}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CMDC 12-question multimodal turn-aligned cache builder (retaining missing-visual subjects) for CP-DML"
    )
    parser.add_argument("--dataset_root", type=str, default=DATASET_ROOT, help="CMDC dataset root directory")
    parser.add_argument("--audio_dir", type=str, default=DEFAULT_AUDIO_DIR, help="CMDC audio cache directory")
    parser.add_argument("--text_dir", type=str, default=DEFAULT_TEXT_DIR, help="CMDC text cache directory")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output aligned turn cache directory")
    args = parser.parse_args()
    preprocess_visual_and_build_turns(
        dataset_root=args.dataset_root,
        audio_dir=args.audio_dir,
        text_dir=args.text_dir,
        output_dir=args.output_dir,
    )
