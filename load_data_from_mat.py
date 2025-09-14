from __future__ import annotations
from typing import Any, List, Tuple, Dict
import numpy as np
import torch
from scipy.io import loadmat


# ---------- helpers ----------

def _unwrap_singleton(obj: Any) -> Any:
    """
    Repeatedly unwrap arrays of size 1 (e.g., (1,1) or (1,)) to get to the inner object.
    """
    while isinstance(obj, np.ndarray) and obj.size == 1:
        obj = obj.flat[0]
    return obj


def get_field(struct_like: Any, name: str) -> Any:
    """
    Robust accessor for MATLAB struct fields loaded via scipy.io.loadmat.

    Supports:
    - mat_struct objects with attribute access (hasattr/getattr)
    - structured ndarrays with dtype.names (field access via ['name'])
    - plain ndarrays that wrap a single object (unwrap first)
    """
    struct_like = _unwrap_singleton(struct_like)

    if hasattr(struct_like, name):
        return _unwrap_singleton(getattr(struct_like, name))

    if isinstance(struct_like, np.ndarray) and struct_like.dtype.names:
        if name not in struct_like.dtype.names:
            raise AttributeError(f"Field '{name}' not found. Available: {struct_like.dtype.names}")
        fld = struct_like[name]
        return _unwrap_singleton(fld)

    if isinstance(struct_like, np.ndarray):
        inner = _unwrap_singleton(struct_like)
        if hasattr(inner, name):
            return _unwrap_singleton(getattr(inner, name))
        if isinstance(inner, np.ndarray) and inner.dtype.names and (name in inner.dtype.names):
            return _unwrap_singleton(inner[name])

    raise TypeError(f"Unsupported struct-like type for field '{name}': {type(struct_like)}")


def pad_or_truncate(arr: np.ndarray, target_len: int) -> np.ndarray:
    """
    Ensure shape (target_len, 3) by truncating or padding with the last row.
    Accepts (T,3) or (3,T) and returns float32.
    """
    if arr.ndim != 2 or (arr.shape[1] != 3 and arr.shape[0] != 3):
        raise ValueError(f"Trajectory has invalid shape {arr.shape}")
    if arr.shape[1] != 3:  # (3, T) -> (T, 3)
        arr = arr.T
    T = arr.shape[0]
    if T == target_len:
        return arr.astype(np.float32, copy=False)
    if T > target_len:
        return arr[:target_len, :].astype(np.float32, copy=False)
    out = np.empty((target_len, 3), dtype=np.float32)
    out[:T, :] = arr.astype(np.float32, copy=False)
    out[T:, :] = arr[T - 1, :]
    return out


# ---------- extraction from .mat (pre only) ----------

def extract_pre_trials(sess_struct: Any) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Extract trajectories, labels, and success arrays from one session's 'pre' block.
    Returns:
      traj_list: list of (Ti,3) float32
      labels:   (N,) int64
      success:  (N,) bool
    """
    pre_blk = get_field(sess_struct, "pre")

    xyz_all = get_field(pre_blk, "xyz_all")
    trials_types = np.array(get_field(pre_blk, "trials_types")).squeeze()
    success = np.array(get_field(pre_blk, "success")).squeeze()

    if not isinstance(xyz_all, np.ndarray):
        raise ValueError(f"xyz_all unexpected type: {type(xyz_all)}")

    xyz_all = _unwrap_singleton(xyz_all)

    if xyz_all.ndim == 2 and xyz_all.shape[0] == 1:
        N = xyz_all.shape[1]
        get_i = lambda i: np.array(_unwrap_singleton(xyz_all[0, i]))
    elif xyz_all.ndim == 2 and xyz_all.shape[1] == 1:
        N = xyz_all.shape[0]
        get_i = lambda i: np.array(_unwrap_singleton(xyz_all[i, 0]))
    elif xyz_all.ndim == 1:
        N = xyz_all.shape[0]
        get_i = lambda i: np.array(_unwrap_singleton(xyz_all[i]))
    else:
        N = xyz_all.shape[0]
        get_i = lambda i: np.array(_unwrap_singleton(xyz_all[i]))

    if trials_types.ndim == 2:
        trials_types = trials_types.squeeze()
    if success.ndim == 2:
        success = success.squeeze()

    if trials_types.shape[0] != N or success.shape[0] != N:
        raise ValueError(f"Mismatch N: xyz_all={N}, trials_types={trials_types.shape}, success={success.shape}")

    traj_list: List[np.ndarray] = []
    labels = np.zeros(N, dtype=np.int64)
    succ = np.zeros(N, dtype=bool)

    for i in range(N):
        arr = get_i(i)
        if arr.ndim == 2 and arr.shape[1] == 3:
            pass
        elif arr.ndim == 2 and arr.shape[0] == 3:
            arr = arr.T
        else:
            raise ValueError(f"Trajectory #{i} has unexpected shape {arr.shape} (expected (T,3) or (3,T))")
        traj_list.append(arr.astype(np.float32, copy=False))
        labels[i] = int(trials_types[i])
        succ[i] = bool(success[i])

    return traj_list, labels, succ


def collect_all_pre(mat: Dict[str, np.ndarray]) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Iterate over all sessions in 'all_trajectories' (1 x S) and collect pre-phase trials.
    """
    cell = mat["all_trajectories"]
    cell = _unwrap_singleton(cell)
    if not (isinstance(cell, np.ndarray) and cell.ndim == 2 and cell.shape[0] == 1):
        raise ValueError(f"'all_trajectories' unexpected shape: {getattr(cell, 'shape', None)}")

    all_traj: List[np.ndarray] = []
    all_labels: List[int] = []
    all_success: List[bool] = []

    S = cell.shape[1]
    for s in range(S):
        sess_struct = _unwrap_singleton(cell[0, s])
        if isinstance(sess_struct, np.ndarray) and sess_struct.size == 1:
            sess_struct = _unwrap_singleton(sess_struct)
        traj_list, labels, succ = extract_pre_trials(sess_struct)
        all_traj.extend(traj_list)
        all_labels.extend(labels.tolist())
        all_success.extend(succ.tolist())

    return all_traj, np.array(all_labels, dtype=np.int64), np.array(all_success, dtype=bool)


# ---------- averaging successful trials by color ----------

def average_successful_by_color(
    trajectories: List[np.ndarray],
    labels: np.ndarray,
    success: np.ndarray,
    seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, int]]:
    """
    Filter successes, group by color, average trajectories per color.
    Returns:
      X_avg: (C, seq_len, 3) float32
      y_idx: (C,) long, compact indices 0..C-1
      idx2label: mapping compact_index -> original label
    """
    keep = np.nonzero(success)[0]
    if keep.size == 0:
        raise ValueError("No successful pre trials found.")

    traj_s = [trajectories[i] for i in keep]
    lab_s = labels[keep]

    uniq_labels = sorted(set(int(v) for v in lab_s))
    label2compact = {lab: i for i, lab in enumerate(uniq_labels)}
    idx2label = {i: lab for lab, i in label2compact.items()}

    buckets: Dict[int, List[np.ndarray]] = {label2compact[l]: [] for l in uniq_labels}
    for arr, lab in zip(traj_s, lab_s):
        ci = label2compact[int(lab)]
        buckets[ci].append(pad_or_truncate(arr, seq_len))

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    for ci in sorted(buckets.keys()):
        group = np.stack(buckets[ci], axis=0)  # (K, seq_len, 3)
        avg = group.mean(axis=0)               # (seq_len, 3)
        X_list.append(avg.astype(np.float32, copy=False))
        y_list.append(ci)

    X_avg = torch.from_numpy(np.stack(X_list, axis=0))            # (C, seq_len, 3)
    y_idx = torch.from_numpy(np.array(y_list, dtype=np.int64))    # (C,)
    return X_avg, y_idx, idx2label


def load_pre_data_from_mat(mat_path: str, seq_len: int = 150) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, int]]:
    """
    Load .mat, take only 'pre' trials, filter successes, average per color.
    Returns:
      X_avg: (C, seq_len, 3)
      y_idx: (C,)
      idx2label: dict compact_index -> original color label
    """
    mat = loadmat(mat_path, squeeze_me=False, struct_as_record=False)
    if "all_trajectories" not in mat:
        raise KeyError("Expected 'all_trajectories' in .mat file.")
    trajectories, labels, success = collect_all_pre(mat)
    return average_successful_by_color(trajectories, labels, success, seq_len)


# ---------- CLI sanity check ----------

if __name__ == "__main__":
    import os

    MAT_PATH = "trajectories.mat"

    print("[cwd]", os.getcwd())
    print("[exists]", os.path.exists(MAT_PATH), "->", MAT_PATH)

    X_avg, y_idx, idx2label = load_pre_data_from_mat(MAT_PATH, seq_len=150)

    print("\n=== SUMMARY ===")
    print("X_avg shape:", tuple(X_avg.shape))
    print("y_idx:", y_idx.tolist())
    print("idx2label:", idx2label)
    print("num colors (C):", X_avg.shape[0])
    print("seq_len (T):", X_avg.shape[1])

