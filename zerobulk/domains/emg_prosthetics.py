"""Domain: Prosthetic Bionic Arm — REAL Human 8-Channel Forearm Surface EMG (UCI #481).

Automatically downloads and caches the real UCI "EMG Data for Gestures" dataset
(36 human subjects wearing an 8-channel circular MYO Thalmic forearm armband
performing 6 hand gestures: 1=rest, 2=fist, 3=wrist flexion, 4=wrist extension,
5=radial deviation, 6=ulnar deviation).

Circular ring topology (channel 8 wraps back to channel 1 around the forearm!)
maps natively onto ZeroBulk1DCliffordBulk(circular=True) with 0 bulk params.
Also evaluates real-world prosthetic failure modes:
  - Strictly unseen subjects (cross-subject zero-shot + few-shot calibration)
  - 1-electrode armband rotation shift (donning/doffing sleeve drift!)
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

UCI_EMG_URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"


@dataclass
class RealEMGDataset:
    X: np.ndarray            # (N, T=64, M=8) float32 circular ring EMG windows
    y: np.ndarray            # (N,) int64 in {0..5} (6 hand gestures)
    subject_ids: np.ndarray  # (N,) int64 in {1..36}
    gesture_names: List[str]


def load_real_uci_emg(
    data_dir: Path,
    window_len: int = 64,
    stride: int = 48,
    max_subjects: int = 24,
) -> RealEMGDataset:
    """Download (if needed) and segment REAL UCI 8-channel Myo forearm EMG recordings."""
    zip_path = data_dir / "emg_gestures.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 1_000_000:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = zip_path.with_suffix(".tmp")
        urllib.request.urlretrieve(UCI_EMG_URL, tmp)
        os.replace(tmp, zip_path)

    all_X: List[np.ndarray] = []
    all_y: List[int] = []
    all_s: List[int] = []

    with zipfile.ZipFile(zip_path) as zf:
        txt_files = sorted(n for n in zf.namelist() if n.endswith(".txt") and "/README" not in n)
        for name in txt_files:
            # Folder name is subject id '01'..'36'
            parts = name.split("/")
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            subj_id = int(parts[1])
            if subj_id > max_subjects:
                continue

            with zf.open(name) as f:
                raw = f.read().decode("latin1", errors="ignore")
            # Fast numpy load skipping header line
            try:
                arr = np.loadtxt(io.StringIO(raw), skiprows=1, dtype=np.float32)
            except Exception:
                continue
            if arr.ndim != 2 or arr.shape[1] < 10:
                continue

            emg = arr[:, 1:9]                  # (L, 8) circular forearm ring channels
            cls = arr[:, 9].astype(np.int64)   # 0=unmarked, 1..6=gestures (7=rare)

            # Robust global scaling per recording (preserves relative channel energy across gestures!)
            emg = emg - np.median(emg, axis=0, keepdims=True)
            scale = np.std(emg) + 1e-6
            emg = np.clip(emg / scale, -8.0, 8.0)

            # Extract pure single-gesture contiguous windows (labels 1..6 -> 0..5)
            L = len(cls)
            for start in range(0, L - window_len, stride):
                c_win = cls[start : start + window_len]
                c0 = int(c_win[0])
                if c0 < 1 or c0 > 6:
                    continue
                if np.all(c_win == c0):
                    all_X.append(emg[start : start + window_len])
                    all_y.append(c0 - 1)
                    all_s.append(subj_id)

    X_arr = np.stack(all_X, axis=0).astype(np.float32)
    y_arr = np.array(all_y, dtype=np.int64)
    s_arr = np.array(all_s, dtype=np.int64)

    return RealEMGDataset(
        X=X_arr,
        y=y_arr,
        subject_ids=s_arr,
        gesture_names=[
            "hand_rest",
            "fist_clench",
            "wrist_flexion",
            "wrist_extension",
            "radial_deviation",
            "ulnar_deviation",
        ],
    )
