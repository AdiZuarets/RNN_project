import os
import torch
import matplotlib.pyplot as plt
from model import ColorToTrajectoryModel
from load_data_from_mat import load_pre_data_from_mat

# Output directory
OUT_DIR = "eval_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Load checkpoint
ckpt = torch.load("trained_rate_rnn.pt", map_location="cpu")
C = ckpt["num_colors"]
T = ckpt["seq_len"]
hidden_size = ckpt["hidden_size"]
input_duration = ckpt["input_duration"]
mu = ckpt["norm_mu"]       # (1,1,3)
sigma = ckpt["norm_sigma"] # (1,1,3)

# Rebuild model
model = ColorToTrajectoryModel(
    num_colors=C,
    hidden_size=hidden_size,
    dt=ckpt.get("dt", 0.1),
    tau=ckpt.get("tau", 1.0),
    activation=ckpt.get("activation", "tanh"),
)
model.load_state_dict(ckpt["model_state"])
model.eval()

# Load ground truth trajectories (original scale)
X_avg, _, idx2label = load_pre_data_from_mat("trajectories.mat", seq_len=T)  # (C,T,3)

def denorm(y_norm: torch.Tensor) -> torch.Tensor:
    return y_norm * sigma + mu

endpoint_errors = []

for i in range(C):
    # Build one-hot input for color i
    x = torch.zeros(1, T, C)
    x[:, :input_duration, i] = 1.0

    with torch.no_grad():
        y_pred_norm = model(x)                 # (1,T,3) normalized
        y_pred = denorm(y_pred_norm).squeeze(0)  # (T,3) original scale

    y_gt = X_avg[i]  # (T,3) original scale

    # Endpoint error (L2 at final time step)
    end_err = torch.norm(y_pred[-1] - y_gt[-1]).item()
    endpoint_errors.append(end_err)

    final_norm = torch.norm(y_gt[-1]).item() + 1e-9
    rel = 100.0 * end_err / final_norm
    print(f"Color {i} (orig {idx2label[i]}): endpoint abs={end_err:.3f}, rel={rel:.1f}%")

    # # XY trajectory plot
    # plt.figure(figsize=(6, 6))
    # plt.plot(y_gt[:, 0], y_gt[:, 1], label="GT", linewidth=2)
    # plt.plot(y_pred[:, 0], y_pred[:, 1], label="Pred", linestyle="--")
    # plt.title(f"Color {i} (orig label {idx2label[i]})")
    # plt.xlabel("X")
    # plt.ylabel("Y")
    # plt.legend()
    # plt.axis("equal")
    # plt.savefig(os.path.join(OUT_DIR, f"color_{i}_trajectory_xy.png"))
    # plt.close()

    # X, Y, Z over time
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    names = ["X", "Y", "Z"]
    for j in range(3):
        axes[j].plot(y_gt[:, j], label="GT", linewidth=2)
        axes[j].plot(y_pred[:, j], label="Pred", linestyle="--")
        axes[j].set_ylabel(names[j])
        axes[j].legend()
    axes[-1].set_xlabel("Time step")
    fig.suptitle(f"Color {i} - Time series")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"color_{i}_trajectory_xyz_timeseries.png"))
    plt.close()

# Save summary file
mean_err = sum(endpoint_errors) / len(endpoint_errors)
summary_path = os.path.join(OUT_DIR, "evaluation_summary.txt")
with open(summary_path, "w") as f:
    for i, err in enumerate(endpoint_errors):
        f.write(f"Color {i} ({idx2label[i]}): endpoint_error={err:.4f}\n")
    f.write(f"\nMean endpoint error: {mean_err:.4f}\n")

print("Endpoint errors per color:", endpoint_errors)
print("Mean endpoint error:", mean_err)
print(f"Saved all results to {OUT_DIR}/")
