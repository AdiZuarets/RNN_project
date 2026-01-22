import os
import math
import random
import numpy as np
import torch
import torch.nn.functional as F

from model import ColorToTrajectoryModel
from load_data_from_mat import load_pre_data_from_mat

# -------------------- Reproducibility --------------------
SEED = 124


def set_seed(seed: int = SEED):
    """Set random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -------------------- Configuration --------------------
CKPT_PATH = "trained_rate_rnn.pt"
OUT_CKPT = "trained_rate_rnn_dyn_cem.pt"
DATA_PATH = "trajectories.mat"  # Required for ground truth comparison
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Task Settings ---
# We focus on a single target (Color 3) to learn the specific bias for this movement.
COLOR_INDEX = 3 - 1

# --- Reward & Penalty Settings ---
SMOOTH_SEC = 0.4  # Smoothing window for firing rate
STD_FACTOR = 1.5  # Threshold = Mean + 1.5 * Std

# This weight forces the network to stay close to the original trajectory.
# High value = Strict adherence to original movement (Null Space).
# Low value = Freedom to move the arm wildly to satisfy the neuron.
MOVEMENT_PENALTY_WEIGHT = 50.0

# --- CEM Hyperparameters ---
NUM_SAMPLES = 64
ELITE_FRAC = 0.2
ITERS = 50
INIT_SIGMA = 0.08
MIN_SIGMA = 0.02
MOMENTUM = 0.7


# -------------------- Helper Functions --------------------

def build_one_hot_sequence(num_colors: int, seq_len: int, color_index: int, input_duration: int) -> torch.Tensor:
    """Creates the input tensor for a specific color."""
    x = torch.zeros(1, seq_len, num_colors, dtype=torch.float32)
    on = min(input_duration, seq_len)
    idx = max(0, min(color_index, num_colors - 1))
    x[:, :on, idx] = 1.0
    return x


def smooth_moving_avg(x_bt: torch.Tensor, win_steps: int) -> torch.Tensor:
    """Applies a centered moving average smoothing."""
    if win_steps <= 1:
        return x_bt
    kernel = torch.ones(1, 1, win_steps, device=x_bt.device, dtype=x_bt.dtype) / win_steps
    y = F.conv1d(x_bt.unsqueeze(1), kernel, padding=win_steps // 2)
    return y.squeeze(1)


@torch.no_grad()
def rollout_with_bias_and_pred(model: ColorToTrajectoryModel, x: torch.Tensor, b: torch.Tensor):
    """
    Runs the RNN with a constant bias 'b' injected at every step.
    Returns:
        r_stack: Hidden states (B, T, H)
        y_pred:  Predicted trajectory (B, T, 3)
    """
    cell = model.rnn.cell
    B, T, _ = x.shape
    H = cell.hidden_size
    x = x.to(DEVICE)
    b = b.view(1, -1).to(DEVICE)

    r_t = torch.zeros(B, H, device=DEVICE, dtype=x.dtype)
    states = []
    factor = cell.dt / cell.tau

    for t in range(T):
        x_t = x[:, t, :]
        # Dynamics: drive = W*r + U*x + bias
        drive = torch.matmul(r_t, cell.W.T) + torch.matmul(x_t, cell.U.T) + b
        phi = cell.phi(drive)
        drdt = -r_t + phi
        r_t = r_t + factor * drdt
        states.append(r_t)

    r_stack = torch.stack(states, dim=1)  # (B, T, H)

    # Compute output trajectory (Readout layer)
    y_pred = model.readout(r_stack)  # (B, T, 3)

    return r_stack, y_pred


@torch.no_grad()
def get_target_neuron_stats(model: ColorToTrajectoryModel, x: torch.Tensor, smooth_steps: int):
    """
    Identifies the target neuron (Last one in the top 3rd active neurons)
    and calculates its baseline mean and std.
    """
    # 1. Run baseline (No bias)
    r0, _ = rollout_with_bias_and_pred(model, x, torch.zeros(model.rnn.cell.hidden_size).to(DEVICE))
    r0 = r0.squeeze(0)  # (T, H)

    # 2. Smooth activity
    r0_s = smooth_moving_avg(r0.transpose(0, 1), smooth_steps).transpose(0, 1)

    # 3. Pick Target
    activity = r0_s.abs().mean(dim=0)
    H = activity.numel()
    sorted_vals, sorted_idx = torch.sort(activity, descending=True)

    # Top third logic
    k = max(1, int(math.ceil(H / 3.0)))
    pick_pos = k - 1
    target_j = int(sorted_idx[pick_pos].item())

    # 4. Calc Stats
    neuron_activity = r0_s[:, target_j]
    base_mean = neuron_activity.mean().item()
    base_std = neuron_activity.std().item()

    print(f"[Baseline] Selected Target Neuron: {target_j}")
    print(f"           Baseline Mean: {base_mean:.4f}, Std: {base_std:.4f}")

    return target_j, base_mean, base_std


@torch.no_grad()
def compute_reward(model: ColorToTrajectoryModel,
                   x: torch.Tensor,
                   b: torch.Tensor,
                   target_j: int,
                   smooth_steps: int,
                   thresh: float,
                   y_gt_norm: torch.Tensor) -> tuple:
    """
    Calculates the combined reward:
    Reward = (Activity_Score) - (Penalty_Weight * Movement_Error)
    """
    # Run model with candidate bias
    r_biased, y_pred_norm = rollout_with_bias_and_pred(model, x, b)

    # 1. Activity Score (maximize time above threshold)
    rj = r_biased[:, :, target_j].squeeze(0)
    rj_s = smooth_moving_avg(rj.unsqueeze(0), smooth_steps).squeeze(0)
    activity_score = (rj_s > thresh).float().mean().item()

    # 2. Movement Error (MSE vs Ground Truth)
    # y_gt_norm is (1, T, 3)
    mse = F.mse_loss(y_pred_norm, y_gt_norm.to(DEVICE))

    # 3. Total Reward
    total_reward = activity_score - (MOVEMENT_PENALTY_WEIGHT * mse.item())

    return total_reward, activity_score, mse.item()


# -------------------- Main Execution --------------------

def main():
    set_seed(SEED)

    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Cannot compute movement penalty.")
        return

    # 1. Load Model & Config
    print(f"Loading model from {CKPT_PATH}...")
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    C, T, H = ckpt["num_colors"], ckpt["seq_len"], ckpt["hidden_size"]
    dt = ckpt.get("dt", 0.05)
    tau = ckpt.get("tau", 1.0)
    act = ckpt.get("activation", "relu")
    input_duration = ckpt.get("input_duration", T)

    mu = ckpt["norm_mu"].to(DEVICE)
    sigma = ckpt["norm_sigma"].to(DEVICE)

    # 2. Prepare Model & Input
    model = ColorToTrajectoryModel(num_colors=C, hidden_size=H, dt=dt, tau=tau, activation=act).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x_input = build_one_hot_sequence(C, T, COLOR_INDEX, input_duration).to(DEVICE)

    # 3. Load Ground Truth (for Penalty)
    # We load the trajectory for the SPECIFIC target we are training on (Color 2)
    X_avg, _, _ = load_pre_data_from_mat(DATA_PATH, seq_len=T)
    y_gt_original = X_avg[COLOR_INDEX].unsqueeze(0).to(DEVICE)  # (1, T, 3)
    # Normalize GT to match model output space
    y_gt_norm = (y_gt_original - mu) / sigma

    # 4. Setup Thresholds
    smooth_steps = max(1, int(round(SMOOTH_SEC / dt)))
    target_j, base_mean, base_std = get_target_neuron_stats(model, x_input, smooth_steps)

    calculated_threshold = base_mean + (STD_FACTOR * base_std) + 1e-4
    print(f"[Config] Reward Threshold: {calculated_threshold:.4f}")
    print(f"[Config] Movement Penalty Weight: {MOVEMENT_PENALTY_WEIGHT}")

    # 5. CEM Optimization Loop
    mu_dist = torch.zeros(H, device=DEVICE)  # Mean of the bias distribution
    sigma_dist = torch.full((H,), INIT_SIGMA, device=DEVICE)  # Std of the bias distribution
    elite_k = max(1, int(round(NUM_SAMPLES * ELITE_FRAC)))

    best_total_reward = -1e9
    best_bias = None

    print("\nStarting Constrained Optimization (CEM)...")
    print(f"{'Iter':<5} | {'Reward':<10} | {'Activity':<10} | {'MSE Error':<10}")
    print("-" * 45)

    for it in range(1, ITERS + 1):
        # Sample candidate biases
        eps = torch.randn(NUM_SAMPLES, H, device=DEVICE)
        samples = mu_dist.view(1, H) + eps * sigma_dist.view(1, H)

        rewards = []
        act_scores = []
        mse_scores = []

        # Evaluate population
        for i in range(NUM_SAMPLES):
            r_tot, r_act, r_mse = compute_reward(
                model, x_input, samples[i], target_j, smooth_steps, calculated_threshold, y_gt_norm
            )
            rewards.append(r_tot)
            act_scores.append(r_act)
            mse_scores.append(r_mse)

        # Select Elites
        rewards_np = np.array(rewards)
        order = np.argsort(-rewards_np)  # Descending order
        elite_idx = order[:elite_k]
        elites = samples[elite_idx]

        # Check for new best solution
        curr_best_idx = elite_idx[0]
        if rewards_np[curr_best_idx] > best_total_reward:
            best_total_reward = rewards_np[curr_best_idx]
            best_bias = elites[0].detach().clone()

            # Print update
            print(
                f"{it:<5} | {best_total_reward:<10.4f} | {act_scores[curr_best_idx]:<10.4f} | {mse_scores[curr_best_idx]:<10.5f}")

        # Update Distribution (CEM step)
        new_mu = elites.mean(dim=0)
        new_sigma = elites.std(dim=0).clamp_min(MIN_SIGMA)
        mu_dist = MOMENTUM * mu_dist + (1.0 - MOMENTUM) * new_mu
        sigma_dist = MOMENTUM * sigma_dist + (1.0 - MOMENTUM) * new_sigma

    # 6. Save Results
    torch.save(
        {
            **ckpt,
            "dyn_bias_best": best_bias.cpu() if best_bias is not None else None,
            "dyn_target_neuron": int(target_j),
            "dyn_color_index": int(COLOR_INDEX),
            "dyn_smooth_steps": int(smooth_steps),
            "dyn_thresh": float(calculated_threshold),
            "dyn_base_mean": float(base_mean),
            "dyn_base_std": float(base_std),
            "dyn_penalty_weight": float(MOVEMENT_PENALTY_WEIGHT)
        },
        OUT_CKPT
    )
    print(f"\nOptimization complete. Model saved to {OUT_CKPT}")


if __name__ == "__main__":
    main()