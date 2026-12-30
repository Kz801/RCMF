import functools
import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset


VISUAL_KINEMATICS_DIM = 84


def _pid_sort_key(fname_or_pid: str) -> Tuple[int, int, str]:
    pid = fname_or_pid[:-10] if fname_or_pid.endswith("_turns.pth") else fname_or_pid
    m = re.match(r"^(HC|MDD)0*(\d+)$", str(pid).strip(), flags=re.IGNORECASE)
    if m:
        grp = 0 if m.group(1).upper() == "HC" else 1
        return (grp, int(m.group(2)), str(pid))
    return (2, 0, str(pid))


def normalize_cmdc_pid(pid: str) -> str:

    cleaned = re.sub(r"\s+", "", str(pid).strip()).upper()
    m = re.match(r"^(HC|MDD)0*(\d+)$", cleaned)
    if m:
        return f"{m.group(1)}{int(m.group(2)):02d}"
    return cleaned


def resolve_official_split_xlsx(split_csv_dir: Optional[Union[str, os.PathLike]]) -> Path:

    if split_csv_dir is None or str(split_csv_dir).strip() == "":
        raise FileNotFoundError(
            "split_csv_dir is None; cannot load official 5FoldSplitInfo.xlsx."
        )
    base = Path(split_csv_dir)
    if base.is_file() and base.suffix.lower() == ".xlsx":
        return base
    candidates = [
        base / "part8" / "5FoldSplitInfo.xlsx",
        base / "5FoldSplitInfo.xlsx",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    cand_str = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Official CMDC split file 5FoldSplitInfo.xlsx not found (checked: {cand_str}）。"
        "Verify the official dataset path; fallback to StratifiedKFold is disabled."
    )


def _xlsx_cell_ref_to_rc(ref: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^([A-Za-z]+)(\d+)$", str(ref).strip())
    if not m:
        return None
    col_idx = 0
    for ch in m.group(1).upper():
        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
    row_idx = int(m.group(2))
    if col_idx <= 0 or row_idx <= 0:
        return None
    return (row_idx - 1, col_idx - 1)


def _read_xlsx_sheets_with_merges(xlsx_path: Path) -> List[Tuple[str, List[List[str]]]]:

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = set(zf.namelist())
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    txt = "".join(t.text or "" for t in si.iter() if t.tag.endswith("}t") or t.tag == "t")
                    shared_strings.append(txt)

        rels_map: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    norm_target = target.lstrip("/")
                    if not norm_target.startswith("xl/"):
                        norm_target = f"xl/{norm_target}"
                    rels_map[rid] = norm_target

        sheet_targets: List[Tuple[str, str]] = []
        if "xl/workbook.xml" in names:
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for elem in wb_root.iter():
                if elem.tag.endswith("}sheet") or elem.tag == "sheet":
                    sname = elem.attrib.get("name", "Sheet")
                    rid = ""
                    for ak, av in elem.attrib.items():
                        if ak.endswith("}id") or ak == "r:id":
                            rid = av
                            break
                    target = rels_map.get(rid, "")
                    if target in names:
                        sheet_targets.append((sname, target))

        if not sheet_targets:
            ws_files = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            sheet_targets = [(Path(wf).stem, wf) for wf in ws_files]

        results: List[Tuple[str, List[List[str]]]] = []
        for sname, target in sheet_targets:
            root = ET.fromstring(zf.read(target))
            grid: Dict[Tuple[int, int], str] = {}
            max_r = -1
            max_c = -1
            prev_r = -1

            for r_node in root.iter():
                if not (r_node.tag.endswith("}row") or r_node.tag == "row"):
                    continue
                r_attr = r_node.attrib.get("r", "")
                r_idx = (int(r_attr) - 1) if r_attr.isdigit() else (prev_r + 1)
                prev_r = r_idx
                prev_c = -1

                for c_node in list(r_node):
                    if not (c_node.tag.endswith("}c") or c_node.tag == "c"):
                        continue
                    ref = c_node.attrib.get("r", "")
                    rc = _xlsx_cell_ref_to_rc(ref) if ref else None
                    if rc is not None:
                        cur_r, cur_c = rc
                    else:
                        cur_r, cur_c = r_idx, prev_c + 1
                    prev_c = cur_c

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

                    cleaned = str(val).strip()
                    if cleaned:
                        grid[(cur_r, cur_c)] = cleaned
                    max_r = max(max_r, cur_r)
                    max_c = max(max_c, cur_c)

            for mc_node in root.iter():
                if not (mc_node.tag.endswith("}mergeCell") or mc_node.tag == "mergeCell"):
                    continue
                mref = mc_node.attrib.get("ref", "")
                if ":" not in mref:
                    continue
                start_ref, end_ref = mref.split(":", 1)
                start_rc = _xlsx_cell_ref_to_rc(start_ref)
                end_rc = _xlsx_cell_ref_to_rc(end_ref)
                if start_rc is None or end_rc is None:
                    continue
                r1, c1 = start_rc
                r2, c2 = end_rc
                top_val = grid.get((r1, c1), "")
                if top_val:
                    for rr in range(r1, r2 + 1):
                        for cc in range(c1, c2 + 1):
                            if not grid.get((rr, cc), ""):
                                grid[(rr, cc)] = top_val
                    max_r = max(max_r, r2)
                    max_c = max(max_c, c2)

            if max_r < 0 or max_c < 0:
                results.append((sname, []))
                continue

            rows_out: List[List[str]] = [
                [grid.get((rr, cc), "") for cc in range(max_c + 1)]
                for rr in range(max_r + 1)
            ]
            results.append((sname, rows_out))

    return results


def _parse_official_pid_spec(spec: str, group_prefix: str) -> List[str]:

    prefix = group_prefix.strip().upper()
    if prefix not in ("HC", "MDD"):
        raise ValueError(f"Unsupported CMDC group prefix: {group_prefix!r}")
    if not spec or not str(spec).strip():
        return []

    pids: List[str] = []
    for raw_part in re.split(r"[&,，;]+", str(spec)):
        part = raw_part.strip()
        if not part:
            continue
        m_range = re.match(
            r"^(?:(HC|MDD)\s*)?0*(\d+)\s*-\s*(?:(HC|MDD)\s*)?0*(\d+)$",
            part,
            flags=re.IGNORECASE,
        )
        if m_range:
            p1, n1_s, p2, n2_s = m_range.groups()
            for ep in (p1, p2):
                if ep is not None and ep.upper() != prefix:
                    raise ValueError(f"Official split prefix mismatch: expected {prefix}, got {part!r}")
            lo, hi = int(n1_s), int(n2_s)
            if lo > hi:
                raise ValueError(f"Official split range inverted: {part!r}")
            for num in range(lo, hi + 1):
                pids.append(normalize_cmdc_pid(f"{prefix}{num}"))
            continue

        m_single = re.match(r"^(?:(HC|MDD)\s*)?0*(\d+)$", part, flags=re.IGNORECASE)
        if m_single:
            ep, num_s = m_single.groups()
            if ep is not None and ep.upper() != prefix:
                raise ValueError(f"Official split prefix mismatch: expected {prefix}, got {part!r}")
            pids.append(normalize_cmdc_pid(f"{prefix}{int(num_s)}"))
            continue

        raise ValueError(f"Failed to parse official split ID expression: {spec!r} (token={part!r})")

    return list(dict.fromkeys(pids))


def load_official_5fold_splits(
    split_xlsx_path: Union[str, os.PathLike],
    num_folds: int = 5,
) -> Dict[int, Dict[str, List[str]]]:

    xlsx_path = Path(split_xlsx_path)
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"Official 5-fold split file not found: {xlsx_path}")

    sheets = _read_xlsx_sheets_with_merges(xlsx_path)
    for _, rows in sheets:
        in_all_block = False
        split_hdr_row: Optional[List[str]] = None
        col_map: Dict[str, int] = {}
        folds_spec: Dict[int, Dict[str, List[str]]] = {}

        for row in rows:
            if not any(cell.strip() for cell in row):
                continue
            row_low = [cell.strip().lower() for cell in row]
            joined_low = " ".join(c for c in row_low if c)

            if "all subjects" in joined_low:
                in_all_block = True
                split_hdr_row = None
                col_map = {}
                continue

            if not in_all_block:
                continue

            if "45 subjects" in joined_low or "with video" in joined_low:
                break

            if "train" in row_low and "test" in row_low and not col_map:
                split_hdr_row = row_low
                continue

            if split_hdr_row is not None and ("mdd" in row_low and "hc" in row_low) and not col_map:
                for c_idx in range(min(len(split_hdr_row), len(row_low))):
                    top = split_hdr_row[c_idx]
                    sub = row_low[c_idx]
                    if top in ("train", "test") and sub in ("mdd", "hc"):
                        col_map[f"{top}_{sub}"] = c_idx
                continue

            first_nonempty = next((c for c in row_low if c), "")
            m_fold = re.match(r"^fold\s*(\d+)$", first_nonempty, flags=re.IGNORECASE)
            if m_fold:
                if set(col_map.keys()) != {"train_mdd", "train_hc", "test_mdd", "test_hc"}:
                    raise RuntimeError(
                        f"Official split table {xlsx_path} missing Train/Test x MDD/HC header mapping: {col_map}"
                    )
                fold_id = int(m_fold.group(1))
                max_req_col = max(col_map.values())
                if len(row) <= max_req_col:
                    raise RuntimeError(f"Official split table {xlsx_path} Fold {fold_id} has insufficient columns: {row}")

                train_mdd = _parse_official_pid_spec(row[col_map["train_mdd"]], "MDD")
                train_hc = _parse_official_pid_spec(row[col_map["train_hc"]], "HC")
                test_mdd = _parse_official_pid_spec(row[col_map["test_mdd"]], "MDD")
                test_hc = _parse_official_pid_spec(row[col_map["test_hc"]], "HC")

                if not (train_mdd or train_hc) or not (test_mdd or test_hc):
                    raise RuntimeError(f"Official split table {xlsx_path} Fold {fold_id} contains an empty Train or Test list.")

                folds_spec[fold_id] = {
                    "train_mdd": train_mdd,
                    "train_hc": train_hc,
                    "test_mdd": test_mdd,
                    "test_hc": test_hc,
                    "train_pids": train_hc + train_mdd,
                    "test_pids": test_hc + test_mdd,
                }

        if in_all_block:
            expected_folds = set(range(1, num_folds + 1))
            if set(folds_spec.keys()) != expected_folds:
                raise RuntimeError(
                    f"Official split table {xlsx_path} subject block does not contain all folds 1..{num_folds}："
                    f"parsed {sorted(folds_spec.keys())}"
                )
            return folds_spec

    raise RuntimeError(
        f"Not found in official split table {xlsx_path} does not contain the 'Stratified 5-fold cross validation for all subjects' block."
    )


def _align_last_dim(t: torch.Tensor, expected_dim: int) -> torch.Tensor:

    cur_dim = t.size(-1)
    if cur_dim == expected_dim:
        return t
    if cur_dim < expected_dim:
        pad_shape = list(t.shape[:-1]) + [expected_dim - cur_dim]
        pad = torch.zeros(pad_shape, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=-1)
    return t[..., :expected_dim]


def _extract_valid_mask(item: dict, key: str, seq: torch.Tensor, k: int) -> torch.Tensor:

    if key in item and item[key] is not None:
        m = item[key].bool().view(-1)
        if m.numel() >= k:
            return m[:k]
        out = torch.zeros(k, dtype=torch.bool)
        out[:m.numel()] = m
        return out
    return seq[:k].abs().sum(dim=-1) > 1e-8


def _get_turn_frames(turns, idx: int, expected_dim: int) -> Optional[torch.Tensor]:

    if isinstance(turns, torch.Tensor):
        if turns.dim() == 2 and idx < turns.size(0):
            row = torch.nan_to_num(turns[idx].float(), nan=0.0, posinf=0.0, neginf=0.0)
            return _align_last_dim(row.unsqueeze(0), expected_dim)
        return None
    if not isinstance(turns, (list, tuple)) or idx >= len(turns):
        return None
    t = turns[idx]
    if not isinstance(t, torch.Tensor):
        return None
    if t.dim() >= 2 and t.size(0) > 0 and t.size(-1) > 0:
        frames = torch.nan_to_num(t.reshape(-1, t.size(-1)).float(), nan=0.0, posinf=0.0, neginf=0.0)
        return _align_last_dim(frames, expected_dim)
    if t.dim() == 1 and t.numel() > 0:
        row = torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return _align_last_dim(row.unsqueeze(0), expected_dim)
    return None


def _extract_visual_kinematics(
    au_turns,
    pose_turns,
    gaze_turns,
    visual_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    def _seq_len(obj) -> int:
        if isinstance(obj, torch.Tensor):
            return int(obj.size(0)) if obj.dim() >= 1 else 0
        if isinstance(obj, (list, tuple)):
            return len(obj)
        return 0

    k = min(_seq_len(au_turns), _seq_len(pose_turns), _seq_len(gaze_turns))
    if k == 0:
        return torch.zeros(0, VISUAL_KINEMATICS_DIM, dtype=torch.float32)

    v_mask = visual_valid.bool().view(-1) if visual_valid is not None else None
    out = torch.zeros(k, VISUAL_KINEMATICS_DIM, dtype=torch.float32)

    for idx in range(k):
        if v_mask is not None and (idx >= v_mask.numel() or not bool(v_mask[idx].item())):
            continue


        au_f = _get_turn_frames(au_turns, idx, 20)
        au_feat = torch.zeros(60, dtype=torch.float32)
        if au_f is not None and au_f.size(0) > 0 and au_f.abs().sum().item() > 1e-8:
            t_au = int(au_f.size(0))
            au_mean = au_f.mean(dim=0)
            if t_au > 1:
                au_std = au_f.std(dim=0, unbiased=False)
                au_vel = (au_f[1:] - au_f[:-1]).abs().mean(dim=0)
            else:
                au_std = torch.zeros(20, dtype=torch.float32)
                au_vel = torch.zeros(20, dtype=torch.float32)
            au_feat = torch.cat([au_mean, au_std, au_vel], dim=0)


        pose_f = _get_turn_frames(pose_turns, idx, 6)
        pose_feat = torch.zeros(12, dtype=torch.float32)
        if pose_f is not None and pose_f.size(0) > 1 and pose_f.abs().sum().item() > 1e-8:
            t_p = int(pose_f.size(0))
            t_xyz = pose_f[:, :3]
            r_xyz = pose_f[:, 3:6]

            v_t = torch.linalg.norm(t_xyz[1:] - t_xyz[:-1], dim=-1)
            v_t_mean = v_t.mean()
            v_t_std = v_t.std(unbiased=False) if v_t.numel() > 1 else torch.zeros((), dtype=torch.float32)

            v_r = torch.linalg.norm(r_xyz[1:] - r_xyz[:-1], dim=-1)
            v_r_mean = v_r.mean()
            v_r_std = v_r.std(unbiased=False) if v_r.numel() > 1 else torch.zeros((), dtype=torch.float32)
            v_r_p90 = torch.quantile(v_r, 0.90)

            if t_p > 2:
                a_r = torch.linalg.norm(r_xyz[2:] - 2.0 * r_xyz[1:-1] + r_xyz[:-2], dim=-1)
                a_r_mean = a_r.mean()
            else:
                a_r_mean = torch.zeros((), dtype=torch.float32)

            pose_disp = pose_f.std(dim=0, unbiased=False)
            pose_feat = torch.cat(
                [
                    torch.stack([v_t_mean, v_t_std, v_r_mean, v_r_std, v_r_p90, a_r_mean]),
                    pose_disp,
                ],
                dim=0,
            )


        gaze_f = _get_turn_frames(gaze_turns, idx, 12)
        gaze_feat = torch.zeros(12, dtype=torch.float32)
        if gaze_f is not None and gaze_f.size(0) > 1 and gaze_f[:, :6].abs().sum().item() > 1e-8:
            t_g = int(gaze_f.size(0))
            g6 = gaze_f[:, :6]

            v_g = torch.linalg.norm(g6[1:] - g6[:-1], dim=-1)
            v_g_mean = v_g.mean()
            v_g_std = v_g.std(unbiased=False) if v_g.numel() > 1 else torch.zeros((), dtype=torch.float32)
            v_g_p90 = torch.quantile(v_g, 0.90)

            if t_g > 2:
                a_g = torch.linalg.norm(g6[2:] - 2.0 * g6[1:-1] + g6[:-2], dim=-1)
                a_g_mean = a_g.mean()
            else:
                a_g_mean = torch.zeros((), dtype=torch.float32)

            gaze_disp = g6.std(dim=0, unbiased=False)
            burst_ratio = (v_g > (v_g_mean + v_g_std + 1e-8)).float().mean()
            v_g_sum = float(v_g.sum().item())
            if v_g.numel() > 1 and v_g_sum > 1e-8:
                p_v = v_g / v_g_sum
                pos_p = p_v[p_v > 1e-12]
                vel_entropy = (
                    -(pos_p * torch.log(pos_p)).sum() / math.log(float(v_g.numel()))
                    if pos_p.numel() > 0
                    else torch.zeros((), dtype=torch.float32)
                )
            else:
                vel_entropy = torch.zeros((), dtype=torch.float32)

            gaze_feat = torch.cat(
                [
                    torch.stack([v_g_mean, v_g_std, v_g_p90, a_g_mean]),
                    gaze_disp,
                    torch.stack([burst_ratio, vel_entropy]),
                ],
                dim=0,
            )

        out[idx] = torch.nan_to_num(
            torch.cat([au_feat, pose_feat, gaze_feat], dim=0),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

    return out


def load_cmdc_data(
    cache_dir: str,
    split_csv_dir: Optional[str] = None,
    turns_subdir: str = "pt_cache_turns_clean",
) -> List[dict]:

    del split_csv_dir
    cand_primary = os.path.join(cache_dir, turns_subdir)
    cand_legacy = os.path.join(cache_dir, "pt_cache_turns")
    if os.path.isdir(cand_primary):
        turns_dir = cand_primary
    elif os.path.isdir(cand_legacy):
        turns_dir = cand_legacy
        print(f"Cache directory not found: {cand_primary}; falling back to: {turns_dir}")
    else:
        turns_dir = cache_dir
    print(f"[load_cmdc_data] Loading turn cache: {turns_dir}")

    if not os.path.isdir(turns_dir):
        raise FileNotFoundError(
            f"CMDC turn cache directory not found: {turns_dir}. Run cmdc/preprocess_text.py, "
            f"cmdc/preprocess_audio.py, and cmdc/preprocess_visual.py in order."
        )

    turn_files = sorted((f for f in os.listdir(turns_dir) if f.endswith("_turns.pth")), key=_pid_sort_key)
    subs: List[dict] = []

    for fname in turn_files:
        pth = os.path.join(turns_dir, fname)
        item = torch.load(pth, map_location="cpu", weights_only=False)
        if not isinstance(item, dict) or "text_turns" not in item or "wavlm_turns" not in item:
            raise RuntimeError(
                f"Invalid CMDC turn cache ({pth}), missing text_turns / wavlm_turns. "
                f"Re-run cmdc/preprocess_visual.py."
            )

        pid = str(item.get("pid", fname[:-10]))
        t_seq = torch.nan_to_num(item["text_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
        if t_seq.dim() == 1:
            t_seq = t_seq.unsqueeze(0)

        if "wavlm_layer_means" in item and item["wavlm_layer_means"] is not None:
            a_seq = torch.nan_to_num(
                item["wavlm_layer_means"].float().mean(dim=1),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        else:
            w_turns = torch.nan_to_num(item["wavlm_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
            a_seq = w_turns[:, :1024] if w_turns.size(-1) >= 1024 else w_turns

        raw_v_mask = item.get("visual_valid", None)
        if "au_turns" in item and "pose_turns" in item and "gaze_turns" in item:
            v_seq = _extract_visual_kinematics(
                item["au_turns"],
                item["pose_turns"],
                item["gaze_turns"],
                visual_valid=raw_v_mask,
            )
        elif "visual_turns" in item and item["visual_turns"] is not None:
            v_seq = torch.nan_to_num(item["visual_turns"].float(), nan=0.0, posinf=0.0, neginf=0.0)
            if v_seq.dim() == 1:
                v_seq = v_seq.unsqueeze(0)
        else:
            v_seq = torch.zeros(t_seq.size(0), VISUAL_KINEMATICS_DIM, dtype=torch.float32)

        k = min(t_seq.size(0), a_seq.size(0), v_seq.size(0))
        if k == 0:
            continue

        t_val = _extract_valid_mask(item, "text_valid", t_seq, k)
        a_val = _extract_valid_mask(item, "audio_valid", a_seq, k)
        v_val = _extract_valid_mask(item, "visual_valid", v_seq, k)

        t_seq = t_seq[:k] * t_val.unsqueeze(-1).float()
        a_seq = a_seq[:k] * a_val.unsqueeze(-1).float()
        v_seq = v_seq[:k] * v_val.unsqueeze(-1).float()

        y_raw = item["phq9"] if "phq9" in item else item["label"]
        y_val = float(y_raw.item() if torch.is_tensor(y_raw) else y_raw)

        if "mdd_binary" in item and item["mdd_binary"] is not None:
            mdd_raw = item["mdd_binary"]
            mdd_bin = float(mdd_raw.item() if torch.is_tensor(mdd_raw) else mdd_raw)
        else:
            mdd_bin = 1.0 if pid.upper().startswith("MDD") else 0.0

        subs.append({
            "pid": pid,
            "text": t_seq,
            "audio": a_seq,
            "visual": v_seq,
            "text_valid": t_val,
            "audio_valid": a_val,
            "visual_valid": v_val,
            "has_visual": bool(v_val.any().item()),
            "y": y_val,
            "mdd_binary": mdd_bin,
            "official_fold": int(item.get("official_fold", -1)),
            "official_test_folds": list(item.get("official_test_folds", [])),
        })

    if subs:
        for mod in ("text", "audio", "visual"):
            ref_dim = max((int(r[mod].size(1)) for r in subs), default=0)
            if ref_dim > 0:
                for r in subs:
                    if r[mod].size(1) != ref_dim:
                        r[mod] = _align_last_dim(r[mod], ref_dim) * r[f"{mod}_valid"].unsqueeze(-1).float()

    return subs


def _lin_ccc_1d(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:

    p = pred.detach().double().view(-1)
    t = target.detach().double().view(-1)
    if p.numel() < 2 or t.numel() != p.numel():
        return 0.0
    pm = p.mean()
    tm = t.mean()
    pv = ((p - pm) ** 2).mean()
    tv = ((t - tm) ** 2).mean()
    cov = ((p - pm) * (t - tm)).mean()
    denom = pv + tv + (pm - tm) ** 2 + eps
    val = float((2.0 * cov / denom).item())
    return 0.0 if (math.isnan(val) or math.isinf(val)) else val


def _safe_zscore(
    x_f: torch.Tensor,
    mu: torch.Tensor,
    sd: torch.Tensor,
    clip_z: float,
) -> torch.Tensor:

    valid_dim = sd > 1e-5
    safe_sd = torch.where(valid_dim, sd, torch.ones_like(sd))
    z = torch.where(
        valid_dim,
        torch.clamp((x_f - mu) / safe_sd, -clip_z, clip_z),
        torch.zeros_like(x_f),
    )
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_subject_oas_components(
    X_sub_c: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:

    n_v, dim = int(X_sub_c.size(0)), int(X_sub_c.size(1))
    _, s, Vt = torch.linalg.svd(X_sub_c, full_matrices=False)
    evals = s.pow(2) / float(max(n_v, 1))
    tr_c = float(evals.sum().item())
    tr_c2 = float(evals.pow(2).sum().item())
    mu = tr_c / float(max(dim, 1))

    if mu <= 1e-12 or n_v <= 1 or dim <= 1:
        rho = 1.0
    else:
        num = (1.0 - 2.0 / float(dim)) * tr_c2 + tr_c * tr_c
        den = (float(n_v) + 1.0 - 2.0 / float(dim)) * (tr_c2 - (tr_c * tr_c) / float(dim))
        if den <= 1e-12 or (not math.isfinite(num)) or (not math.isfinite(den)):
            rho = 1.0
        else:
            rho = min(max(num / den, 0.0), 1.0)

    floor_val = max(1e-4 * mu, 1e-6)
    lam_sub = ((1.0 - rho) * evals + rho * mu).clamp(min=floor_val)
    lam_perp = max(rho * mu, floor_val)
    inv_sqrt_sub = torch.rsqrt(lam_sub)
    inv_sqrt_perp = 1.0 / math.sqrt(lam_perp)
    return Vt, inv_sqrt_sub, inv_sqrt_perp, rho


def _compute_analytic_loocv_on_matrix(
    subj_means: torch.Tensor,
    sub_valid: torch.Tensor,
    y_norm_tr: torch.Tensor,
) -> dict:

    n_tr = int(subj_means.size(0))
    n_dim = int(subj_means.size(1))
    n_v = int(sub_valid.sum().item()) if sub_valid.numel() > 0 else 0
    if n_tr == 0 or n_dim == 0 or n_v < 3:
        return {
            "loo_lambda": 1e6,
            "loo_r2": 0.0,
            "loo_ccc": 0.0,
            "loo_df": 0.0,
            "w_ridge_anchor": torch.zeros(n_dim, dtype=torch.float32),
            "loo_preds_norm": torch.zeros(n_tr, dtype=torch.float64),
        }

    X_v = subj_means[sub_valid].to(dtype=torch.float64)
    y_v = y_norm_tr[sub_valid].to(dtype=torch.float64)

    X_bar = X_v.mean(dim=0, keepdim=True)
    X_c = X_v - X_bar
    y_bar = y_v.mean()
    y_c = y_v - y_bar

    U, s, Vt = torch.linalg.svd(X_c, full_matrices=False)
    s2 = s.pow(2)
    lambdas = torch.logspace(-2.0, 6.0, steps=60, dtype=torch.float64)

    d = s2.unsqueeze(0) / (s2.unsqueeze(0) + lambdas.unsqueeze(1))
    Ut_y = U.T @ y_c

    y_hat = y_bar + (d * Ut_y.unsqueeze(0)) @ U.T
    H_diag = ((1.0 / float(n_v)) + (d @ (U.pow(2).T))).clamp(max=1.0 - 1e-6)

    e_loo = (y_v.unsqueeze(0) - y_hat) / (1.0 - H_diag)
    y_loo = y_v.unsqueeze(0) - e_loo
    mse_loo = e_loo.pow(2).mean(dim=1)

    best_g = int(torch.argmin(mse_loo).item())
    loo_lambda = float(lambdas[best_g].item())
    loo_mse = float(mse_loo[best_g].item())
    var_yv = float(y_v.var(unbiased=False).item())
    loo_r2 = 1.0 - loo_mse / max(var_yv, 1e-12)
    y_loo_best = y_loo[best_g]
    loo_ccc = _lin_ccc_1d(y_loo_best, y_v)
    loo_df = float(d[best_g].sum().item())

    if loo_r2 > 0.0:
        w_ridge = (Vt.T @ ((s / (s2 + loo_lambda)) * Ut_y)).float()
        w_ridge = torch.nan_to_num(w_ridge, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        w_ridge = torch.zeros(n_dim, dtype=torch.float32)

    loo_preds_norm = torch.zeros(n_tr, dtype=torch.float64)
    loo_preds_norm[sub_valid] = y_loo_best

    return {
        "loo_lambda": loo_lambda,
        "loo_r2": loo_r2,
        "loo_ccc": loo_ccc,
        "loo_df": loo_df,
        "w_ridge_anchor": w_ridge,
        "loo_preds_norm": loo_preds_norm,
    }


def _rbf_sq_dists(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    a2 = A.pow(2).sum(dim=1, keepdim=True)
    b2 = B.pow(2).sum(dim=1, keepdim=True).T
    return (a2 + b2 - 2.0 * (A @ B.T)).clamp(min=0.0)


def _fit_rbf_1mod_loocv(
    X_v: torch.Tensor,
    y_v: torch.Tensor,
    gam_grid: Tuple[float, ...] = (0.1, 0.2, 0.4, 0.8),
    alpha_grid: Optional[torch.Tensor] = None,
) -> dict:

    if alpha_grid is None:
        alpha_grid = torch.logspace(-1.5, 2.0, 20, dtype=torch.float64)
    n_v, dim = int(X_v.size(0)), int(X_v.size(1))
    X = X_v.to(dtype=torch.float64)
    y = y_v.to(dtype=torch.float64)
    y_bar = y.mean()
    yc = y - y_bar
    var_y = float(yc.pow(2).mean().item())
    d2 = _rbf_sq_dists(X, X) / max(float(dim), 1.0)
    best = (1e18, 0.2, 1.0, None, None)
    for g in gam_grid:
        K = torch.exp(-float(g) * d2)
        Kr = K.mean(dim=1, keepdim=True)
        Kc = K - Kr - K.mean(dim=0, keepdim=True) + K.mean()
        Kc = 0.5 * (Kc + Kc.T)
        evals, U = torch.linalg.eigh(Kc)
        evals = evals.clamp(min=0.0)
        Ut_y = U.T @ yc
        for al in alpha_grid:
            a = float(al.item())
            d = evals / (evals + a)
            yhat = y_bar + U @ (d * Ut_y)
            H_diag = (1.0 / float(n_v) + (U.pow(2) @ d)).clamp(max=1.0 - 1e-6)
            e_loo = (y - yhat) / (1.0 - H_diag)
            mse = float(e_loo.pow(2).mean().item())
            if mse < best[0]:
                best = (mse, float(g), a, (Kr, evals, U, Ut_y), y - e_loo)
    mse_b, g_b, a_b, (Kr_b, evals_b, U_b, Ut_y_b), y_loo = best
    r2 = 1.0 - mse_b / max(var_y, 1e-12)
    alpha_vec = U_b @ (Ut_y_b / (evals_b + a_b))
    alpha_vec = alpha_vec - alpha_vec.mean()
    bias_eff = float((y_bar - (alpha_vec * Kr_b.view(-1)).sum()).item())
    return {
        "loo_r2": float(r2),
        "gamma": float(g_b) / max(float(dim), 1.0),
        "alpha_reg": float(a_b),
        "dual_w": alpha_vec.float(),
        "bias": float(bias_eff),
        "loo_preds_norm": y_loo,
    }


def _fit_tp_rbf_loocv(
    X_list: List[torch.Tensor],
    y_norm: torch.Tensor,
    gam_grid: Tuple[float, ...] = (0.15, 0.3, 0.5, 0.8, 1.2),
    alpha_grid: Optional[torch.Tensor] = None,
) -> dict:

    if alpha_grid is None:
        alpha_grid = torch.logspace(-1.5, 1.5, 24, dtype=torch.float64)
    n = int(y_norm.numel())
    tot_d = float(sum(int(x.size(1)) for x in X_list))
    D2 = torch.zeros((n, n), dtype=torch.float64)
    for X in X_list:
        Xd = X.to(dtype=torch.float64)
        D2 = D2 + _rbf_sq_dists(Xd, Xd)
    D2 = D2 / max(tot_d, 1.0)
    y = y_norm.to(dtype=torch.float64)
    y_bar = y.mean()
    yc = y - y_bar
    var_y = float(yc.pow(2).mean().item())
    best = (1e18, 0.5, 1.0, None, None)
    for g in gam_grid:
        K = torch.exp(-float(g) * D2)
        Kr = K.mean(dim=1, keepdim=True)
        Kc = K - Kr - K.mean(dim=0, keepdim=True) + K.mean()
        Kc = 0.5 * (Kc + Kc.T)
        evals, U = torch.linalg.eigh(Kc)
        evals = evals.clamp(min=0.0)
        Ut_y = U.T @ yc
        for al in alpha_grid:
            a = float(al.item())
            d = evals / (evals + a)
            yhat = y_bar + U @ (d * Ut_y)
            H_diag = (1.0 / float(n) + (U.pow(2) @ d)).clamp(max=1.0 - 1e-6)
            e_loo = (y - yhat) / (1.0 - H_diag)
            mse = float(e_loo.pow(2).mean().item())
            if mse < best[0]:
                best = (mse, float(g), a, (Kr, evals, U, Ut_y), y - e_loo)
    mse_b, g_b, a_b, (Kr_b, evals_b, U_b, Ut_y_b), y_loo = best
    alpha_vec = U_b @ (Ut_y_b / (evals_b + a_b))
    alpha_vec = alpha_vec - alpha_vec.mean()
    bias = float((y_bar - (alpha_vec * Kr_b.view(-1)).sum()).item())
    return {
        "loo_r2": float(1.0 - mse_b / max(var_y, 1e-12)),
        "gamma": float(g_b) / max(tot_d, 1.0),
        "alpha": float(a_b),
        "centers_cat": torch.cat([x.to(dtype=torch.float32) for x in X_list], dim=1),
        "dual_w": alpha_vec.float(),
        "bias": float(bias),
        "loo_preds_norm": y_loo.float(),
    }


def _augment_adaptive_rkhs(
    stats: Dict[str, dict],
    subj_means_map: Dict[str, torch.Tensor],
    sub_valid_map: Dict[str, torch.Tensor],
    loo_r2s: Dict[str, float],
    loo_preds_map: Dict[str, torch.Tensor],
    y_norm_tr: torch.Tensor,
    mods: Tuple[str, ...],
    r2_floor: float,
    allow_rbf: bool = True,
    allow_tp: bool = True,
) -> bool:

    if not allow_rbf or y_norm_tr.numel() < 4:
        return False
    n_tr = int(y_norm_tr.numel())
    any_rbf = False
    all_rbf = len(mods) > 0
    for m in mods:
        dim = int(stats[m]["out_dim"])
        sv = sub_valid_map[m]
        n_v = int(sv.sum().item())
        if dim > 0 and n_v >= dim and n_v >= 4:
            fit = _fit_rbf_1mod_loocv(subj_means_map[m][sv], y_norm_tr[sv])
            r2_lin_best = max(float(loo_r2s.get(m, 0.0)), float(r2_floor))
            if math.isfinite(fit["loo_r2"]) and float(fit["loo_r2"]) > r2_lin_best:
                stats[m]["use_rbf"] = True
                stats[m]["rbf_centers"] = subj_means_map[m][sv].float()
                stats[m]["rbf_gamma"] = float(fit["gamma"])
                stats[m]["rbf_dual_anchor"] = fit["dual_w"]
                stats[m]["rbf_bias_anchor"] = float(fit["bias"])
                lp = torch.zeros(n_tr, dtype=torch.float64)
                lp[sv] = fit["loo_preds_norm"].to(dtype=torch.float64)
                stats[m]["rbf_loo_preds"] = lp.float()
                loo_r2s[m] = float(fit["loo_r2"])
                loo_preds_map[m] = lp
                any_rbf = True
            else:
                stats[m]["use_rbf"] = False
                all_rbf = False
        else:
            stats[m]["use_rbf"] = False
            all_rbf = False

    if allow_tp and all_rbf and len(mods) >= 2:
        tot_d = sum(int(stats[m]["out_dim"]) for m in mods)
        m_all = torch.stack([sub_valid_map[m] for m in mods], dim=0).all(dim=0)
        n_joint = int(m_all.sum().item())
        if tot_d > 0 and n_joint >= tot_d and n_joint >= 8:
            r2_ceil = max(1.0 - r2_floor, r2_floor + 1e-4)
            tau0_tmp = {}
            for m in mods:
                r2_raw = float(loo_r2s.get(m, 0.0))
                r2_t = min(max(r2_raw if math.isfinite(r2_raw) else r2_floor, r2_floor), r2_ceil)
                tau0_tmp[m] = r2_t / (1.0 - r2_t)
            t_sum = max(sum(tau0_tmp.values()), 1e-12)
            f_indep = sum((tau0_tmp[m] / t_sum) * loo_preds_map[m][m_all] for m in mods)
            ym = y_norm_tr[m_all]
            var_ym = float((ym - ym.mean()).pow(2).mean().item())
            r2_indep = 1.0 - float((ym - f_indep).pow(2).mean().item()) / max(var_ym, 1e-12)
            tp = _fit_tp_rbf_loocv([subj_means_map[m][m_all] for m in mods], ym)
            if math.isfinite(tp["loo_r2"]) and float(tp["loo_r2"]) > r2_indep + 0.005:
                res_loo = torch.zeros(n_tr, dtype=torch.float32)
                res_loo[m_all] = tp["loo_preds_norm"] - f_indep.float()
                tp_full = torch.zeros(n_tr, dtype=torch.float32)
                tp_full[m_all] = tp["loo_preds_norm"]
                stats["tp_ker"] = {
                    "use_tp": True,
                    "centers_cat": tp["centers_cat"],
                    "gamma": float(tp["gamma"]),
                    "dual_w": tp["dual_w"],
                    "bias": float(tp["bias"]),
                    "res_loo": res_loo,
                    "tp_loo_preds": tp_full,
                    "f_indep_weights": {m: float(tau0_tmp[m] / t_sum) for m in mods},
                    "r2_indep": float(r2_indep),
                    "r2_tp": float(tp["loo_r2"]),
                }
    return any_rbf


def compute_fold_stats(
    subs: List[dict],
    tr_idx: List[int],
    clip_z: float = 5.0,
    mods: Tuple[str, ...] = ("text", "audio", "visual"),
    d_lat: int = 16,
    pairwise_err_corr: bool = True,
    allow_rbf: bool = True,
    allow_tp: bool = True,
) -> Dict[str, dict]:

    stats: Dict[str, dict] = {}

    if len(tr_idx) > 0:
        ys = torch.tensor([float(subs[i]["y"]) for i in tr_idx], dtype=torch.float64)
        ys = torch.nan_to_num(ys, nan=0.0, posinf=0.0, neginf=0.0)
        y_mean = float(ys.mean().item())
        y_std = 1.0 if ys.numel() <= 1 else float(ys.std(unbiased=False).clamp(min=1e-5).item())
        y_norm_tr = (ys - y_mean) / max(y_std, 1e-5)
    else:
        y_mean = 0.0
        y_std = 1.0
        y_norm_tr = torch.zeros(0, dtype=torch.float64)

    n_tr = len(tr_idx)
    r2_floor = 1.0 / max(float(n_tr), 2.0)
    loo_r2s: Dict[str, float] = {}
    loo_preds_map: Dict[str, torch.Tensor] = {}
    sub_valid_map: Dict[str, torch.Tensor] = {}
    subj_means_map: Dict[str, torch.Tensor] = {}

    for mod in mods:
        valid_key = f"{mod}_valid"
        dim = max((int(subs[i][mod].size(1)) for i in tr_idx if mod in subs[i]), default=0)

        per_sub_valid: List[Optional[torch.Tensor]] = []
        for i in tr_idx:
            if mod not in subs[i] or subs[i][mod].size(0) == 0:
                per_sub_valid.append(None)
                continue
            x = subs[i][mod]
            v_mask = subs[i].get(valid_key, torch.ones(x.size(0), dtype=torch.bool))[:x.size(0)].bool()
            per_sub_valid.append(x[v_mask] if v_mask.any() else None)

        valid_chunks = [c for c in per_sub_valid if c is not None and c.size(0) > 0]
        if not valid_chunks or dim == 0:
            mu = torch.zeros(1, dim, dtype=torch.float32)
            sd = torch.zeros(1, dim, dtype=torch.float32)
            if dim > 0:
                k_lat = min(int(d_lat), dim)
                init_basis = torch.zeros(int(d_lat), dim, dtype=torch.float32)
                init_basis[:k_lat, :k_lat] = torch.eye(k_lat, dtype=torch.float32)
            else:
                init_basis = torch.empty(0, 0, dtype=torch.float32)
            stats[mod] = {
                "mu": mu,
                "sd": sd,
                "out_dim": dim,
                "init_basis": init_basis,
                "w_ridge_anchor": torch.zeros(dim, dtype=torch.float32),
            }
            loo_r2s[mod] = 0.0
            loo_preds_map[mod] = torch.zeros(n_tr, dtype=torch.float64)
            sub_valid_map[mod] = torch.zeros(n_tr, dtype=torch.bool)
            subj_means_map[mod] = torch.zeros(n_tr, dim, dtype=torch.float64)
            continue

        all_tr = torch.cat(valid_chunks, dim=0).float()
        mu = torch.nan_to_num(all_tr.mean(dim=0, keepdim=True), nan=0.0, posinf=0.0, neginf=0.0)
        if all_tr.size(0) > 1:
            sd = torch.nan_to_num(all_tr.std(dim=0, keepdim=True, unbiased=False), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            sd = torch.zeros(1, dim, dtype=torch.float32)

        subj_means = torch.zeros(n_tr, dim, dtype=torch.float64)
        sub_valid = torch.zeros(n_tr, dtype=torch.bool)
        for pos, c in enumerate(per_sub_valid):
            if c is None or c.size(0) == 0:
                continue
            z_c = _safe_zscore(c.float(), mu, sd, clip_z)
            subj_means[pos] = z_c.double().mean(dim=0)
            sub_valid[pos] = True

        k_lat = min(int(d_lat), dim)
        n_v = int(sub_valid.sum().item())
        if n_v >= 4:
            X_sub = subj_means[sub_valid]
            X_sub_mean = X_sub.mean(dim=0, keepdim=True)
            X_sub_c = X_sub - X_sub_mean
            Vt_sub, inv_sqrt_sub, inv_sqrt_perp, _ = _compute_subject_oas_components(X_sub_c)

            r_eff = int(Vt_sub.size(0))
            k_take = min(k_lat, r_eff)
            basis_top = Vt_sub[:k_take].contiguous().float()
            if k_take < int(d_lat):
                pad_rows = torch.zeros(int(d_lat) - k_take, dim, dtype=torch.float32)
                init_basis = torch.cat([basis_top, pad_rows], dim=0)
            else:
                init_basis = basis_top
            init_basis = torch.nan_to_num(init_basis, nan=0.0, posinf=0.0, neginf=0.0)

            loo_iso = _compute_analytic_loocv_on_matrix(subj_means, sub_valid, y_norm_tr)
            diff_scale = inv_sqrt_sub - inv_sqrt_perp
            proj_sub = X_sub_c @ Vt_sub.T
            X_sub_oas = inv_sqrt_perp * X_sub_c + (proj_sub * diff_scale.unsqueeze(0)) @ Vt_sub
            subj_means_oas = torch.zeros_like(subj_means)
            subj_means_oas[sub_valid] = torch.nan_to_num(X_sub_oas, nan=0.0, posinf=0.0, neginf=0.0)
            loo_oas = _compute_analytic_loocv_on_matrix(subj_means_oas, sub_valid, y_norm_tr)

            if float(loo_oas["loo_r2"]) > max(float(loo_iso["loo_r2"]), r2_floor) + 1e-4:
                loo_res = dict(loo_oas)
                w_oas = loo_oas["w_ridge_anchor"].to(dtype=torch.float64)
                w_orig = inv_sqrt_perp * w_oas + Vt_sub.T @ ((Vt_sub @ w_oas) * diff_scale)
                loo_res["w_ridge_anchor"] = torch.nan_to_num(w_orig.float(), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                loo_res = dict(loo_iso)
        else:
            Z_all = _safe_zscore(all_tr, mu, sd, clip_z).to(dtype=torch.float64)
            n_turns = max(int(Z_all.size(0)), 1)
            C = (Z_all.T @ Z_all) / float(n_turns)
            C = 0.5 * (C + C.T)
            C = torch.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
            _, evecs = torch.linalg.eigh(C)
            basis_top = evecs[:, -k_lat:].flip(dims=[1]).T.contiguous().float()
            if k_lat < int(d_lat):
                pad_rows = torch.zeros(int(d_lat) - k_lat, dim, dtype=torch.float32)
                init_basis = torch.cat([basis_top, pad_rows], dim=0)
            else:
                init_basis = basis_top
            init_basis = torch.nan_to_num(init_basis, nan=0.0, posinf=0.0, neginf=0.0)
            loo_res = _compute_analytic_loocv_on_matrix(subj_means, sub_valid, y_norm_tr)

        if float(loo_res["loo_r2"]) > r2_floor:
            w_ridge_anchor = torch.nan_to_num(
                loo_res["w_ridge_anchor"].float(), nan=0.0, posinf=0.0, neginf=0.0
            )
        else:
            w_ridge_anchor = torch.zeros(dim, dtype=torch.float32)

        loo_r2s[mod] = float(loo_res["loo_r2"])
        loo_preds_map[mod] = loo_res["loo_preds_norm"]
        sub_valid_map[mod] = sub_valid
        subj_means_map[mod] = subj_means

        stats[mod] = {
            "mu": mu,
            "sd": sd,
            "out_dim": dim,
            "init_basis": init_basis,
            "w_ridge_anchor": w_ridge_anchor,
        }

    stats["target"] = {
        "mean": y_mean,
        "std": y_std,
    }

    _augment_adaptive_rkhs(
        stats=stats,
        subj_means_map=subj_means_map,
        sub_valid_map=sub_valid_map,
        loo_r2s=loo_r2s,
        loo_preds_map=loo_preds_map,
        y_norm_tr=y_norm_tr,
        mods=mods,
        r2_floor=r2_floor,
        allow_rbf=allow_rbf,
        allow_tp=allow_tp,
    )

    r2_ceil = max(1.0 - r2_floor, r2_floor + 1e-4)
    tau0: Dict[str, float] = {}
    for m in mods:
        r2_raw = float(loo_r2s.get(m, 0.0))
        if not math.isfinite(r2_raw):
            r2_raw = r2_floor
        r2_tilde = min(max(r2_raw, r2_floor), r2_ceil)
        tau0[m] = r2_tilde / (1.0 - r2_tilde)

    tau0_sum = sum(tau0.values())
    if len(mods) > 0 and tau0_sum > 0.0:
        oos_prior = {m: float(tau0[m] / tau0_sum) for m in mods}
    else:
        uni = 1.0 / float(max(len(mods), 1))
        oos_prior = {m: uni for m in mods}

    M = len(mods)
    if M == 0:
        R_lw = torch.zeros((0, 0), dtype=torch.float64)
    else:
        I_M = torch.eye(M, dtype=torch.float64)
        if n_tr >= 4 and M >= 2:
            if pairwise_err_corr:
                eta_map: Dict[str, torch.Tensor] = {}
                eta_ok: Dict[str, bool] = {}
                for m in mods:
                    v_m = sub_valid_map[m]
                    n_v = int(v_m.sum().item())
                    eta_full = torch.zeros(n_tr, dtype=torch.float64)
                    ok_m = False
                    if n_v >= 4:
                        p_m = loo_preds_map[m][v_m].to(dtype=torch.float64)
                        y_m = y_norm_tr[v_m].to(dtype=torch.float64)
                        p_c = p_m - p_m.mean()
                        y_c = y_m - y_m.mean()
                        beta_m = (p_c * y_c).sum() / y_c.pow(2).sum().clamp(min=1e-12)
                        eta_m = p_c - beta_m * y_c
                        eta_m = torch.nan_to_num(eta_m, nan=0.0, posinf=0.0, neginf=0.0)
                        eta_full[v_m] = eta_m
                        ok_m = True
                    eta_map[m] = eta_full
                    eta_ok[m] = ok_m

                R_hat = I_M.clone()
                phi_off_sum = 0.0
                gamma_off_sum = 0.0
                for i in range(M):
                    mi = mods[i]
                    if not eta_ok[mi]:
                        continue
                    for j in range(i + 1, M):
                        mj = mods[j]
                        if not eta_ok[mj]:
                            continue
                        m_ij = sub_valid_map[mi] & sub_valid_map[mj]
                        n_ij = int(m_ij.sum().item())
                        if n_ij >= 4:
                            ei = eta_map[mi][m_ij]
                            ej = eta_map[mj][m_ij]
                            ei_c = ei - ei.mean()
                            ej_c = ej - ej.mean()
                            si = ei_c.std(unbiased=False)
                            sj = ej_c.std(unbiased=False)
                            if (
                                torch.isfinite(si)
                                and torch.isfinite(sj)
                                and float(si.item()) >= 1e-10
                                and float(sj.item()) >= 1e-10
                            ):
                                zi = ei_c / si
                                zj = ej_c / sj
                                prod_ij = zi * zj
                                r_ij = float(prod_ij.mean().item())
                                if math.isfinite(r_ij):
                                    r_ij = min(max(r_ij, -1.0), 1.0)
                                    phi_ij = float(((prod_ij - r_ij).pow(2).sum() / float(n_ij * n_ij)).item())
                                    if not math.isfinite(phi_ij):
                                        phi_ij = 0.0
                                    R_hat[i, j] = r_ij
                                    R_hat[j, i] = r_ij
                                    phi_off_sum += phi_ij
                                    gamma_off_sum += r_ij * r_ij
                R_hat = torch.nan_to_num(R_hat, nan=0.0, posinf=0.0, neginf=0.0)
                R_hat = 0.5 * (R_hat + R_hat.T)
                R_hat.fill_diagonal_(1.0)
                phi = 2.0 * phi_off_sum
                gamma = 2.0 * gamma_off_sum
                delta_lw = min(max(phi / max(gamma, 1e-12), 0.0), 1.0)
                R_lw = (1.0 - delta_lw) * R_hat + delta_lw * I_M
            else:
                Z = torch.zeros((n_tr, M), dtype=torch.float64)
                for idx, m in enumerate(mods):
                    v_m = sub_valid_map[m]
                    n_v = int(v_m.sum().item())
                    if n_v >= 4:
                        p_m = loo_preds_map[m][v_m].to(dtype=torch.float64)
                        y_m = y_norm_tr[v_m].to(dtype=torch.float64)
                        p_c = p_m - p_m.mean()
                        y_c = y_m - y_m.mean()
                        beta_m = (p_c * y_c).sum() / y_c.pow(2).sum().clamp(min=1e-12)
                        eta_m = p_c - beta_m * y_c
                        eta_mean = eta_m.mean()
                        eta_std = eta_m.std(unbiased=False)
                        if torch.isfinite(eta_std) and float(eta_std.item()) >= 1e-10:
                            Z[v_m, idx] = (eta_m - eta_mean) / eta_std

                Z = torch.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
                R_hat = (Z.T @ Z) / float(max(n_tr, 1))
                R_hat = torch.nan_to_num(R_hat, nan=0.0, posinf=0.0, neginf=0.0)
                R_hat = 0.5 * (R_hat + R_hat.T)
                R_hat.fill_diagonal_(1.0)

                outer = Z.unsqueeze(2) * Z.unsqueeze(1)
                phi = float(((outer - R_hat.unsqueeze(0)).pow(2).sum(dim=(1, 2)).mean() / float(n_tr)).item())
                gamma = float((R_hat - I_M).pow(2).sum().item())
                delta_lw = min(max(phi / max(gamma, 1e-12), 0.0), 1.0)
                R_lw = (1.0 - delta_lw) * R_hat + delta_lw * I_M
        else:
            R_lw = I_M.clone()

        R_lw = torch.nan_to_num(R_lw, nan=0.0, posinf=0.0, neginf=0.0)
        R_lw = 0.5 * (R_lw + R_lw.T)
        R_lw.fill_diagonal_(1.0)
        lam_min = float(torch.linalg.eigvalsh(R_lw).min().item())
        if lam_min < 1e-3:
            alpha = (1e-3 - lam_min) / max(1.0 - lam_min, 1e-12)
            alpha = min(max(alpha, 0.0), 1.0)
            R_lw = (1.0 - alpha) * R_lw + alpha * I_M
            R_lw = 0.5 * (R_lw + R_lw.T)
            R_lw.fill_diagonal_(1.0)

    stats["tau0_prior"] = {m: float(tau0[m]) for m in mods}
    stats["oos_prior"] = oos_prior
    stats["err_corr"] = R_lw.float()
    return stats


def _standardize_valid(
    x: torch.Tensor,
    valid_mask: torch.Tensor,
    stat_dict: Union[dict, Tuple[torch.Tensor, torch.Tensor]],
    clip_z: float,
) -> torch.Tensor:

    if isinstance(stat_dict, dict):
        mu = stat_dict["mu"]
        sd = stat_dict["sd"]
    else:
        mu, sd = stat_dict

    x_f = x.float()
    mu = mu.to(device=x_f.device, dtype=x_f.dtype)
    sd = sd.to(device=x_f.device, dtype=x_f.dtype)
    z = _safe_zscore(x_f, mu, sd, clip_z)
    return z * valid_mask.unsqueeze(-1).to(z.dtype)


class CMDCTurnDataset(Dataset):


    def __init__(
        self,
        subs: List[dict],
        indices: List[int],
        stats: Optional[Dict[str, Union[dict, Tuple[torch.Tensor, torch.Tensor]]]] = None,
        clip_z: float = 5.0,
        mods: Tuple[str, ...] = ("text", "audio", "visual"),
    ):
        self.records = [subs[i] for i in indices]
        self.stats = stats
        self.clip_z = float(clip_z)
        self.mods = tuple(mods)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        k = min(rec[m].size(0) for m in self.mods)
        item = {
            "pid": rec["pid"],
            "y": float(rec["y"]),
            "sample_idx": int(idx),
        }
        for mod in self.mods:
            vm = rec.get(f"{mod}_valid", torch.ones(k, dtype=torch.bool))[:k].bool()
            x = rec[mod][:k]
            if self.stats is not None:
                x = _standardize_valid(x, vm, self.stats[mod], self.clip_z)
            else:
                x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0) * vm.unsqueeze(-1).float()
            item[mod] = x
            item[f"{mod}_valid"] = vm
        return item


def collate_turn_batch(
    batch: List[dict],
    mods: Optional[Tuple[str, ...]] = None,
) -> dict:

    if not batch:
        resolved_mods = tuple(mods) if mods is not None else ()
        out = {
            "mask": torch.zeros(0, 0, dtype=torch.bool),
            "turn_mask": torch.zeros(0, 0, dtype=torch.bool),
            "y": torch.zeros(0, dtype=torch.float32),
            "sample_idx": torch.zeros(0, dtype=torch.long),
        }
        for m in resolved_mods:
            out[m] = torch.zeros(0, 0, 0, dtype=torch.float32)
            out[f"{m}_valid"] = torch.zeros(0, 0, dtype=torch.bool)
        return out

    if mods is None:
        canonical = ("text", "audio", "visual")
        tensor_keys = [
            k
            for k, v in batch[0].items()
            if not k.endswith("_valid")
            and k not in ("pid", "y", "sample_idx", "mask", "turn_mask", "split", "mods")
            and isinstance(v, torch.Tensor)
            and v.dim() == 2
        ]
        ordered = [m for m in canonical if m in tensor_keys]
        extras = [m for m in tensor_keys if m not in canonical]
        resolved_mods = tuple(ordered + extras)
    else:
        resolved_mods = tuple(mods)

    B = len(batch)
    K_max = max(min(item[m].size(0) for m in resolved_mods) for item in batch)

    mod_tensors: Dict[str, torch.Tensor] = {}
    mod_valids: Dict[str, torch.Tensor] = {}
    for m in resolved_mods:
        dm = int(batch[0][m].size(1))
        mod_tensors[m] = torch.zeros(B, K_max, dm, dtype=torch.float32)
        mod_valids[m] = torch.zeros(B, K_max, dtype=torch.bool)

    turn_mask = torch.zeros(B, K_max, dtype=torch.bool)
    y = torch.zeros(B, dtype=torch.float32)
    sample_idx = torch.zeros(B, dtype=torch.long)

    for b, item in enumerate(batch):
        k = min(item[m].size(0) for m in resolved_mods)
        for m in resolved_mods:
            vm = item.get(f"{m}_valid", torch.ones(k, dtype=torch.bool))[:k].bool()
            x = torch.nan_to_num(item[m][:k], nan=0.0, posinf=0.0, neginf=0.0) * vm.unsqueeze(-1).to(item[m].dtype)
            mod_tensors[m][b, :k] = x
            mod_valids[m][b, :k] = vm
        turn_mask[b, :k] = True
        y[b] = item["y"]
        sample_idx[b] = int(item.get("sample_idx", b))

    out = {
        "mask": turn_mask,
        "turn_mask": turn_mask,
        "y": y,
        "sample_idx": sample_idx,
    }
    for m in resolved_mods:
        out[m] = mod_tensors[m]
        out[f"{m}_valid"] = mod_valids[m]
    return out


def build_dataloader(
    subs: List[dict],
    indices: List[int],
    stats: Optional[Dict[str, Union[dict, Tuple[torch.Tensor, torch.Tensor]]]] = None,
    clip_z: float = 5.0,
    batch_size: Optional[int] = 4,
    shuffle: bool = False,
    drop_last: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    mods: Tuple[str, ...] = ("text", "audio", "visual"),
) -> DataLoader:
    mods_tuple = tuple(mods)
    ds = CMDCTurnDataset(subs, indices, stats=stats, clip_z=clip_z, mods=mods_tuple)
    bs = max(1, len(ds)) if batch_size is None else max(1, int(batch_size))
    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=functools.partial(collate_turn_batch, mods=mods_tuple),
    )
