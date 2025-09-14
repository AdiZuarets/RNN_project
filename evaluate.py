# evaluate.py
import torch
import matplotlib.pyplot as plt
from model import ColorToTrajectoryModel
from load_data_from_mat import load_pre_data_from_mat

# --- Load checkpoint ---
ckpt = torch.load("trained_rate_rnn.pt", map_location="cpu")
C = ckpt["num_colors"]
T = ckpt["seq_len"]
hid = ckpt["hidden_size"]
input_duration = ckpt["input_duration"]
mu = ckpt["norm_mu"]           # (1,1,3)
sigma = ckpt["norm_sigma"]     # (1,1,3)

model = ColorToTrajectoryModel(num_colors=C, hidden_size=hid,
                               dt=ckpt.get("dt", 0.1),
                               tau=ckpt.get("tau", 1.0),
                               activation=ckpt.get("activation", "tanh"))
model.load_state_dict(ckpt["model_state"])
model.eval()

# --- Load GT (unnormalized) ---
X_avg, _, idx2label = load_pre_data_from_mat("trajectories.mat", seq_len=T)  # (C,T,3)

def denorm(y_norm: torch.Tensor) -> torch.Tensor:
    return y_norm * sigma + mu

endpoint_errors = []
for i in range(C):
    # Build one-hot input: keep channel i "on" for the whole sequence (as in training)
    x = torch.zeros(1, T, C)
    x[:, :input_duration, i] = 1.0

    with torch.no_grad():
        y_pred_norm = model(x)           # (1,T,3) in normalized space
        y_pred = denorm(y_pred_norm).squeeze(0)  # (T,3) back to original scale

    y_gt = X_avg[i]                      # (T,3) original scale

    # Endpoint error (L2 at final time step) in original units
    end_err = torch.norm(y_pred[-1] - y_gt[-1]).item()
    endpoint_errors.append(end_err)

    # Optional: relative %
    final_norm = torch.norm(y_gt[-1]).item() + 1e-9
    rel = 100.0 * end_err / final_norm
    print(f"Color {i} (orig {idx2label[i]}): endpoint abs={end_err:.3f}, rel={rel:.1f}%")

    # XY plot
    plt.figure(figsize=(6,6))
    plt.plot(y_gt[:,0], y_gt[:,1], label="GT", linewidth=2)
    plt.plot(y_pred[:,0], y_pred[:,1], label="Pred", linestyle="--")
    plt.title(f"Color {i} (orig label {idx2label[i]})")
    plt.xlabel("X"); plt.ylabel("Y"); plt.legend(); plt.axis("equal")
    plt.savefig(f"color_{i}_trajectory_xy.png"); plt.close()

    # Time series X,Y,Z
    fig, axes = plt.subplots(3,1, figsize=(8,8), sharex=True)
    names = ["X","Y","Z"]
    for j in range(3):
        axes[j].plot(y_gt[:,j], label="GT", linewidth=2)
        axes[j].plot(y_pred[:,j], label="Pred", linestyle="--")
        axes[j].set_ylabel(names[j]); axes[j].legend()
    axes[-1].set_xlabel("Time step")
    fig.suptitle(f"Color {i} (orig label {idx2label[i]}) - Time series")
    plt.tight_layout(); plt.savefig(f"color_{i}_trajectory_xyz_timeseries.png"); plt.close()

print("Endpoint errors per color:", endpoint_errors)
print("Mean endpoint error:", sum(endpoint_errors) / len(endpoint_errors))
