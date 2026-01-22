# compare_hidden_timeseries_all.py
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from model import ColorToTrajectoryModel

# --------------- Config ---------------
BASE_CKPT_PATH = "trained_rate_rnn.pt"  # old/base model (no bias)
NEW_CKPT_PATH = "trained_rate_rnn_dyn_cem.pt"  # new ckpt with dyn_bias_best
COLOR_INDEX = 2  # compact color index (0-based)
OUT_DIR = "compare_hidden_timeseries_all"
SAVE_NUMPY = False  # set True if you also want .npy per neuron
RANDOM_SEED = 123


# --------------------------------------

def set_seed(seed: int):
    import random, os
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed);
    np.random.seed(seed);
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_one_hot_sequence(num_colors: int, seq_len: int, color_index: int, input_duration: int) -> torch.Tensor:
    """Return (1, T, C) one-hot; chosen color 'on' for input_duration steps."""
    x = torch.zeros(1, seq_len, num_colors, dtype=torch.float32)
    on = min(input_duration, seq_len)
    idx = max(0, min(color_index, num_colors - 1))
    x[:, :on, idx] = 1.0
    return x


@torch.no_grad()
def rollout_dynamic_bias(model: ColorToTrajectoryModel, x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Dynamic injection each step:
      r_aug = r_t + b
      r_{t+1} = cell(x_t, r_aug)
    Returns: (1, T, H)
    """
    cell = model.rnn.cell
    B, T, _ = x.shape
    H = cell.hidden_size
    r_t = torch.zeros(B, H, dtype=x.dtype)
    states = []
    for t in range(T):
        x_t = x[:, t, :]  # (1, C)
        r_aug = r_t + b.view(1, -1)  # (1, H)
        r_t = cell(x_t, r_aug)  # (1, H)
        states.append(r_t)
    return torch.stack(states, dim=1)  # (1, T, H)


def frac_above_thresh_per_neuron(r_TxH: torch.Tensor, smooth_steps: int, thresh: float) -> torch.Tensor:
    """
    r_TxH: (T,H). Return (H,) = fraction of time above threshold after smoothing.
    Implements smoothing by treating neurons as batch items.
    """
    T, H = r_TxH.shape
    r = r_TxH.T.unsqueeze(1)  # (H,1,T)
    if smooth_steps > 1:
        kernel = torch.ones(1, 1, smooth_steps, device=r.device, dtype=r.dtype) / smooth_steps
        pad = smooth_steps // 2
        r = F.pad(r, (pad, pad), mode="replicate")  # (H,1,T+2*pad)
        r = F.conv1d(r, kernel)  # (H,1,T)
    r_s = r.squeeze(1).T  # (T,H)
    return (r_s > thresh).float().mean(dim=0)  # (H,)


def main():
    set_seed(RANDOM_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    # Load ckpts
    ckpt_base = torch.load(BASE_CKPT_PATH, map_location="cpu")
    ckpt_new = torch.load(NEW_CKPT_PATH, map_location="cpu")

    # Shapes / meta
    C = ckpt_base["num_colors"];
    T = ckpt_base["seq_len"];
    H = ckpt_base["hidden_size"]
    dt = ckpt_base.get("dt", 0.05);
    inpdur = ckpt_base.get("input_duration", T)

    # Bias + metric params from new ckpt
    b = ckpt_new.get("dyn_bias_best", None)
    if b is None:
        raise RuntimeError("dyn_bias_best not found in NEW_CKPT_PATH.")
    smooth_steps = int(ckpt_new.get("dyn_smooth_steps", round(0.4 / dt)))
    thresh = float(ckpt_new.get("dyn_thresh", 0.45))

    # Build model and input
    model = ColorToTrajectoryModel(
        num_colors=C, hidden_size=H,
        dt=ckpt_base.get("dt", 0.05),
        tau=ckpt_base.get("tau", 1.0),
        activation=ckpt_base.get("activation", "tanh")
    )
    model.load_state_dict(ckpt_base["model_state"]);
    model.eval()
    x = build_one_hot_sequence(C, T, COLOR_INDEX, inpdur)  # (1,T,C)

    # Rollouts
    with torch.no_grad():
        r_base = model.rnn(x).squeeze(0).cpu()  # (T,H)
        r_dyn = rollout_dynamic_bias(model, x, b.float()).squeeze(0).cpu()  # (T,H)

    # Per-neuron activity (for title numbers)
    act_base = frac_above_thresh_per_neuron(r_base, smooth_steps, thresh).numpy()  # (H,)
    act_dyn = frac_above_thresh_per_neuron(r_dyn, smooth_steps, thresh).numpy()  # (H,)
    delta = act_dyn - act_base

    # Save one plot per neuron: baseline vs dynamic
    for j in range(H):
        plt.figure(figsize=(8, 3))
        plt.plot(r_base[:, j], label="base", linewidth=2)
        plt.plot(r_dyn[:, j], label="dyn", linestyle="--")
        plt.axhline(thresh, linestyle=":", alpha=0.5)
        plt.axvline(inpdur, linestyle=":", alpha=0.4)
        plt.title(f"Neuron {j} | base={act_base[j]:.3f}, dyn={act_dyn[j]:.3f}, Δ={delta[j]:.3f} | color={COLOR_INDEX}")
        plt.xlabel("time step");
        plt.ylabel("r(t)")
        plt.legend();
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"neuron_{j:03d}_color{COLOR_INDEX}.png"))
        plt.close()

        if SAVE_NUMPY:
            np.save(os.path.join(OUT_DIR, f"neuron_{j:03d}_base_color{COLOR_INDEX}.npy"), r_base[:, j].numpy())
            np.save(os.path.join(OUT_DIR, f"neuron_{j:03d}_dyn_color{COLOR_INDEX}.npy"), r_dyn[:, j].numpy())

    print(f"Saved per-neuron time-series plots to: {OUT_DIR}")
    # Quick sanity print for the target neuron if it exists in the new ckpt
    tj = ckpt_new.get("dyn_target_neuron", None)
    if tj is not None:
        tj = int(tj)
        print(f"Target neuron {tj}: base={act_base[tj]:.4f}, dyn={act_dyn[tj]:.4f}, delta={delta[tj]:.4f}")


if __name__ == "__main__":
    main()
