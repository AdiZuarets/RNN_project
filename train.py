# train.py
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from load_data_from_mat import load_pre_data_from_mat
from model import ColorToTrajectoryModel

# --- Hyperparameters ---
SEQ_LEN = 150
INPUT_DURATION = 50
HIDDEN_SIZE = 128
DT = 0.05
TAU = 1.0
ACTIVATION = "tanh"

LR = 2e-3
EPOCHS = 1500
BATCH_SIZE = 8
WEIGHT_DECAY = 1e-5 #?
GRAD_CLIP = 5.0
ENDPOINT_ALPHA = 20.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load averaged data per color (pre only) ---
X_avg, y_idx, idx2label = load_pre_data_from_mat("trajectories.mat", seq_len=SEQ_LEN)
C = X_avg.shape[0]

# --- Build one-hot input sequences per color (FIXED) ---
color_seq = torch.zeros(C, SEQ_LEN, C, dtype=torch.float32)
on = min(INPUT_DURATION, SEQ_LEN)
for i in range(C):
    color_seq[i, :on, i] = 1.0

# --- Normalize targets (z-score per coordinate) ---
with torch.no_grad():
    mu = X_avg.mean(dim=(0, 1), keepdim=True)                 # (1,1,3)
    sigma = X_avg.std(dim=(0, 1), keepdim=True).clamp_min(1e-6)
    X_norm = (X_avg - mu) / sigma

# --- Dataset / DataLoader ---
dataset = TensorDataset(color_seq, X_norm)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

# --- Model / Optimizer / Loss ---
model = ColorToTrajectoryModel(
    num_colors=C, hidden_size=HIDDEN_SIZE, dt=DT, tau=TAU, activation=ACTIVATION
).to(DEVICE)

optim = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=600, gamma=0.5)
mse = nn.MSELoss()

def endpoint_mse(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return ((y_pred[:, -1, :] - y_true[:, -1, :]) ** 2).mean()

# --- Training loop ---
for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optim.zero_grad()
        y_pred = model(x_batch)
        #Loss = MSE(full trajectory) + α * MSE(endpoint)
        loss = mse(y_pred, y_batch) + ENDPOINT_ALPHA * endpoint_mse(y_pred, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
        optim.step()

        epoch_loss += loss.item() * x_batch.size(0)

    epoch_loss /= len(dataset)
    scheduler.step()

    if epoch % 100 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d} | loss={epoch_loss:.6f} | lr={scheduler.get_last_lr()[0]:.2e}")

# --- Save checkpoint ---
torch.save(
    {
        "model_state": model.state_dict(),
        "num_colors": C,
        "seq_len": SEQ_LEN,
        "input_duration": INPUT_DURATION,
        "hidden_size": HIDDEN_SIZE,
        "norm_mu": mu.cpu(),
        "norm_sigma": sigma.cpu(),
        "dt": DT,
        "tau": TAU,
        "activation": ACTIVATION,
        "idx2label": idx2label,
    },
    "trained_rate_rnn.pt",
)
print("Saved to trained_rate_rnn.pt")
