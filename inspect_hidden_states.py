# inspect_hidden_states.py
import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from random import randint
from model import ColorToTrajectoryModel  # uses RateRNN inside

# ---------- Config ----------
RNN_MODEL_PATH = "trained_rate_rnn.pt"
# COLOR_INDEX = randint(0, 7)  # will be bounded to 0..C-1 after loading
COLOR_INDEX = 2
OUT_DIR = "hidden_plots"  # where to save figures
SAVE_NUMPY = True  # also save arrays as .npy
# Bias settings
APPLY_BIAS = True
BIAS_STD = 0.1  # std for Gaussian bias ~ N(0, BIAS_STD^2)
RANDOM_SEED = 123  # set None to skip seeding


# ----------------------------

def build_one_hot_sequence(num_colors: int, seq_len: int, color_index: int, input_duration: int) -> torch.Tensor:
    """Returns (1, T, C) one-hot sequence with selected color on for input_duration steps."""
    x = torch.zeros(1, seq_len, num_colors, dtype=torch.float32)
    on = min(input_duration, seq_len)
    color_index = max(0, min(color_index, num_colors - 1))
    x[:, :on, color_index] = 1.0
    return x


def rollout_hidden_with_bias_every_step(model: ColorToTrajectoryModel, x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Roll out the hidden states while *injecting the same bias vector at each time step*.
    At each t:
        r_aug = r_t + b
        r_{t+1} = cell(x_t, r_aug)
    so the bias affects W @ r at the NEXT step, propagating through the network.
    Returns (T, H)
    """
    device = next(model.parameters()).device
    x = x.to(device)
    b = b.to(device)

    cell = model.rnn.cell  # RateRNNCell
    H = cell.hidden_size
    T = x.shape[1]

    r_t = torch.zeros(1, H, device=device)
    states = []
    with torch.no_grad():
        for t in range(T):
            x_t = x[:, t, :]       # (1, C)
            r_aug = r_t + b        # inject bias on current state
            r_t = cell(x_t, r_aug) # step using augmented state
            states.append(r_t.clone())

    r_biased = torch.stack(states, dim=1).squeeze(0)  # (T, H)
    return r_biased


def main():
    if RANDOM_SEED is not None:
        torch.manual_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Load checkpoint & reconstruct model ---
    ckpt = torch.load(RNN_MODEL_PATH, map_location="cpu")
    C = ckpt["num_colors"]
    T = ckpt["seq_len"]
    H = ckpt["hidden_size"]
    dt = ckpt.get("dt", 0.1)
    tau = ckpt.get("tau", 1.0)
    act = ckpt.get("activation", "tanh")
    inpdur = ckpt.get("input_duration", T)

    # make sure COLOR_INDEX is valid if chosen earlier
    color_idx = max(0, min(COLOR_INDEX, C - 1))

    model = ColorToTrajectoryModel(
        num_colors=C, hidden_size=H, dt=dt, tau=tau, activation=act
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to("cpu")

    # --- Build input (same format as training/evaluation) ---
    x = build_one_hot_sequence(num_colors=C, seq_len=T, color_index=color_idx, input_duration=inpdur)

    # --- Run RNN to get baseline hidden states (B=1, T, H) ---
    with torch.no_grad():
        r = model.rnn(x)  # (1, T, H)
    r = r.squeeze(0).cpu()  # (T, H)  baseline hidden states (before bias injection)

    # --- Save baseline hidden states (optional) ---
    if SAVE_NUMPY:
        np.save(os.path.join(OUT_DIR, f"hidden_states_color{color_idx}_baseline.npy"), r.numpy())

    # ========== Bias injection with propagation through dynamics ==========
    # Create Gaussian bias vector 'b' (H,) once, constant across time, applied every step.
    if APPLY_BIAS:
        b = torch.randn(H) * BIAS_STD  # (H,)
        b_np = b.numpy()
        print("\n=== Bias vector (length H) ===")
        print(b_np)  # print bias vector for inspection
        if SAVE_NUMPY:
            np.save(os.path.join(OUT_DIR, f"bias_vector_color{color_idx}.npy"), b_np)

        # Roll out dynamics with bias injected at EVERY step (not post-hoc addition)
        r_biased = rollout_hidden_with_bias_every_step(model, x, b).cpu()  # (T, H)
        if SAVE_NUMPY:
            np.save(os.path.join(OUT_DIR, f"hidden_states_color{color_idx}_biased.npy"), r_biased.numpy())
    else:
        r_biased = r  # no change

    # --- Per-neuron time series: overlay baseline vs biased ---
    # Saves one PNG per neuron showing both curves
    for i in range(H):
        plt.figure(figsize=(7, 3))
        plt.plot(r[:, i], label="baseline", linewidth=2)
        plt.plot(r_biased[:, i], label="biased", linestyle="--")
        # mark input on-duration (optional visual cue)
        plt.axvline(inpdur, linestyle=":", alpha=0.4)
        plt.xlabel("time step")
        plt.ylabel(f"r(t) neuron {i}")
        # add bias value to title
        bias_val = float(b[i]) if APPLY_BIAS else 0.0
        plt.title(f"Neuron {i} over time (color {color_idx}) | bias={bias_val:.3f}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"hidden_neuron_{i}_color{color_idx}_baseline_vs_biased.png"))
        plt.close()

    print(f"\nSaved hidden states visualizations to: {OUT_DIR}")
    print(f"H={H}, T={T}, color_index={color_idx}, bias_std={BIAS_STD}, apply_bias={APPLY_BIAS}")


if __name__ == "__main__":
    main()
