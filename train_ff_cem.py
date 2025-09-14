# train_ff_cem.py
import os
import math
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

from model import ColorToTrajectoryModel
from load_data_from_mat import load_pre_data_from_mat

# -------------------- Config --------------------
CKPT_PATH   = "trained_rate_rnn.pt"
OUT_CKPT    = "trained_rate_rnn_ff_cem.pt"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CEM sampling
NUM_SAMPLES = 64          # samples per iteration
ELITE_FRAC  = 0.2         # top fraction kept as elites
ITERS       = 50          # CEM iterations
INIT_SIGMA  = 0.10        # initial std for bias entries
MIN_SIGMA   = 0.02        # floor std to avoid premature collapse
MOMENTUM    = 0.7         # EMA on mu/sigma updates for stability

# Reward definition (BMI-style)
TARGET_NEURON = 7         # index in [0..H-1]
DT             = 0.05     # seconds per step (match your ckpt dt)
SMOOTH_SEC     = 0.4      # ~400ms smoothing window
THRESH         = 0.45     # threshold in hidden scale (tanh in [-1,1])
REWARD_KIND    = "rate_above_thresh"  # or "soft_excess"

# Data loader
BATCH_SIZE = 8
# ------------------------------------------------


def build_dataset_from_ckpt(ckpt: dict):
    C = ckpt["num_colors"]
    T = ckpt["seq_len"]
    inpdur = ckpt.get("input_duration", T)

    # inputs: one-hot per color (as in training)
    color_seq = torch.zeros(C, T, C, dtype=torch.float32)
    on = min(inpdur, T)
    for i in range(C):
        color_seq[i, :on, i] = 1.0

    # load GT for normalization (not used in reward, but we keep parity)
    X_avg, _, _ = load_pre_data_from_mat("trajectories.mat", seq_len=T)
    with torch.no_grad():
        mu = X_avg.mean(dim=(0, 1), keepdim=True)
        sigma = X_avg.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
        X_norm = (X_avg - mu) / sigma
    return color_seq, X_norm


def smooth_moving_avg(x: torch.Tensor, win_steps: int) -> torch.Tensor:
    """x: (B,T) -> smoothed (B,T) via 1D moving average with 'same' padding."""
    if win_steps <= 1:
        return x
    kernel = torch.ones(1, 1, win_steps, device=x.device, dtype=x.dtype) / win_steps
    y = F.conv1d(x.unsqueeze(1), kernel, padding=win_steps // 2)
    return y.squeeze(1)


@torch.no_grad()
def evaluate_reward(model: ColorToTrajectoryModel,
                    loader: DataLoader,
                    bias_vec: torch.Tensor,
                    target_neuron: int,
                    smooth_steps: int,
                    thresh: float,
                    reward_kind: str = "rate_above_thresh") -> float:
    """
    Compute reward for a given bias vector.
    bias_vec: (H,) on DEVICE
    Returns scalar reward (higher is better).
    """
    model.eval()
    total_reward = 0.0
    total_count  = 0

    for x_batch, _ in loader:
        x_batch = x_batch.to(DEVICE)   # (B,T,C)
        B, T, _ = x_batch.shape

        r = model.rnn(x_batch)                     # (B,T,H)
        r_biased = r + bias_vec.view(1, 1, -1)     # add FF bias

        rj = r_biased[:, :, target_neuron]         # (B,T)
        rj_s = smooth_moving_avg(rj, smooth_steps) # (B,T)

        if reward_kind == "rate_above_thresh":
            # fraction of time-steps above threshold
            R = (rj_s > thresh).float().mean(dim=1)   # (B,)
        elif reward_kind == "soft_excess":
            # average of positive excess above threshold
            R = F.relu(rj_s - thresh).mean(dim=1)     # (B,)
        else:
            raise ValueError("Unknown reward_kind")

        total_reward += R.sum().item()
        total_count  += B

    return total_reward / max(1, total_count)


def main():
    # load ckpt and rebuild model
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    C, T, H = ckpt["num_colors"], ckpt["seq_len"], ckpt["hidden_size"]
    dt = ckpt.get("dt", DT); tau = ckpt.get("tau", 1.0); act = ckpt.get("activation", "tanh")

    # dataset
    color_seq, X_norm = build_dataset_from_ckpt(ckpt)
    dataset = TensorDataset(color_seq, X_norm)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # model
    model = ColorToTrajectoryModel(num_colors=C, hidden_size=H, dt=dt, tau=tau, activation=act).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])

    # CEM params: Gaussian over bias vector R^H with diagonal covariance
    mu   = torch.zeros(H, device=DEVICE)      # mean of bias
    sigma = torch.full((H,), INIT_SIGMA, device=DEVICE)  # per-dim std

    smooth_steps = max(1, int(round(SMOOTH_SEC / dt)))
    elite_k = max(1, int(round(NUM_SAMPLES * ELITE_FRAC)))

    best_reward = -1e9
    best_bias   = None

    for it in range(1, ITERS + 1):
        # sample NUM_SAMPLES candidates
        eps = torch.randn(NUM_SAMPLES, H, device=DEVICE)
        samples = mu.view(1, H) + eps * sigma.view(1, H)  # (M,H)

        rewards = []
        for i in range(NUM_SAMPLES):
            rwd = evaluate_reward(
                model, loader, samples[i], TARGET_NEURON,
                smooth_steps, THRESH, reward_kind=REWARD_KIND
            )
            rewards.append(rwd)

        rewards = np.array(rewards)
        order = np.argsort(-rewards)  # descending
        elite_idx = order[:elite_k]
        elites = samples[elite_idx]   # (K,H)

        # keep track of best
        if rewards[elite_idx[0]] > best_reward:
            best_reward = float(rewards[elite_idx[0]])
            best_bias   = elites[0].detach().clone()

        # update mu, sigma (EMA for stability)
        new_mu = elites.mean(dim=0)                    # (H,)
        new_sigma = elites.std(dim=0).clamp_min(MIN_SIGMA)  # avoid collapse

        mu    = MOMENTUM * mu    + (1 - MOMENTUM) * new_mu
        sigma = MOMENTUM * sigma + (1 - MOMENTUM) * new_sigma

        print(f"Iter {it:3d} | best={best_reward:.4f} | "
              f"elite_mean={rewards[elite_idx].mean():.4f} | "
              f"sigma_mean={sigma.mean().item():.4f}")

    # save updated checkpoint with the best bias and the final Gaussian params
    torch.save(
        {
            **ckpt,
            "ff_bias_best": best_bias.cpu(),
            "ff_bias_mu": mu.cpu(),
            "ff_bias_sigma": sigma.cpu(),
            "ff_cem_meta": {
                "iters": ITERS,
                "num_samples": NUM_SAMPLES,
                "elite_frac": ELITE_FRAC,
                "init_sigma": INIT_SIGMA,
                "min_sigma": MIN_SIGMA,
                "momentum": MOMENTUM,
                "target_neuron": TARGET_NEURON,
                "smooth_sec": SMOOTH_SEC,
                "dt": dt,
                "thresh": THRESH,
                "reward_kind": REWARD_KIND,
            }
        },
        OUT_CKPT
    )
    print(f"Saved to {OUT_CKPT} (best_reward={best_reward:.4f})")


if __name__ == "__main__":
    main()
