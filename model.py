import torch
import torch.nn as nn
import torch.nn.functional as F


class RateRNNCell(nn.Module):
    """
    Implements Euler-discretized rate dynamics:
    r_{t+1} = r_t + (dt/tau) * ( -r_t + phi(W r_t + U x_t) )
    """
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dt: float = 0.1,
        tau: float = 1.0,
        activation: str = "relu",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.dt = dt
        self.tau = tau

        self.W = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)  # hidden->hidden
        self.U = nn.Parameter(torch.randn(hidden_size, input_size) * 0.1)   # input->hidden

        if activation == "tanh":
            self.phi = torch.tanh
        elif activation == "relu":
            self.phi = F.relu
        elif activation == "softplus":
            self.phi = F.softplus
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x_t: torch.Tensor, r_t: torch.Tensor) -> torch.Tensor:
        """
        x_t: (B, F_in)
        r_t: (B, H)
        returns r_{t+1}: (B, H)
        """
        # drive = r_t W^T + x_t U^T
        drive = torch.matmul(r_t, self.W.T) + torch.matmul(x_t, self.U.T)
        # φ_t = φ(drive)
        phi_term = self.phi(drive)
        # dr/dt = -r_t + φ_t
        drdt = -r_t + phi_term
        # r_{t+1} = r_t + (Δt / τ) * ( -r_t + φ(Wr_t + Ux_t))
        r_next = r_t + (self.dt / self.tau) * drdt
        return r_next


class RateRNN(nn.Module):
    """
    Unrolls RateRNNCell over time and returns hidden states (B, T, H).
    """
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        dt: float = 0.1,
        tau: float = 1.0,
        activation: str = "relu",
    ):
        super().__init__()
        self.cell = RateRNNCell(
            input_size=input_size,
            hidden_size=hidden_size,
            dt=dt,
            tau=tau,
            activation=activation,
        )

    def forward(self, x: torch.Tensor, r0: torch.Tensor | None = None) -> torch.Tensor:
        """
        x:  (B, T, F_in)
        r0: (B, H) optional initial state
        returns r: (B, T, H)

        Given:
          r_0 (often 0),  x_0, x_1, ..., x_{T-1}

        For t = 0..T-1:
          drive_t = W r_t + U x_t
          φ_t     = φ(drive_t)
          r_{t+1} = r_t + (Δt/τ) ( -r_t + φ_t )

        Return:
          [r_1, r_2, ..., r_T]  as a tensor of shape (B, T, H)

        """
        B, T, _ = x.shape
        H = self.cell.hidden_size
        r_t = torch.zeros(B, H, device=x.device, dtype=x.dtype) if r0 is None else r0

        states = []
        for t in range(T):
            x_t = x[:, t, :]
            r_t = self.cell(x_t, r_t)
            states.append(r_t.unsqueeze(1))
        return torch.cat(states, dim=1)


class ColorToTrajectoryModel(nn.Module):
    """
    Wraps RateRNN and adds a linear readout V: hidden -> output (e.g., 3D trajectory).
    """
    def __init__(
        self,
        num_colors: int,
        hidden_size: int = 64,
        output_size: int = 3,
        dt: float = 0.1,
        tau: float = 1.0,
        activation: str = "relu",
    ):
        super().__init__()
        self.rnn = RateRNN(
            input_size=num_colors,
            hidden_size=hidden_size,
            dt=dt,
            tau=tau,
            activation=activation,
        )
        self.readout = nn.Linear(hidden_size, output_size, bias=False)

    def forward(self, color_seq: torch.Tensor, r0: torch.Tensor | None = None) -> torch.Tensor:
        """
        color_seq: (B, T, num_colors) one-hot over time
        returns:   (B, T, output_size)
        """
        r = self.rnn(color_seq, r0=r0)      # (B, T, H)
        y = self.readout(r)                 # (B, T, O)
        return y


def build_color_sequence(
    color_index: int,
    num_colors: int,
    seq_len: int,
    input_duration: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Builds a (1, T, num_colors) one-hot sequence where the chosen color is on
    for the first input_duration steps and zero afterwards.
    """
    device = device or torch.device("cpu")
    x = torch.zeros(1, seq_len, num_colors, device=device, dtype=dtype)
    on_steps = min(input_duration, seq_len)
    x[:, :on_steps, color_index] = 1.0
    return x


@torch.no_grad()
def generate_trajectory(
    model: ColorToTrajectoryModel,
    color_index: int,
    num_colors: int,
    seq_len: int,
    input_duration: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Generates a trajectory (T, output_size) for a given color index using a trained model.
    """
    model.eval()
    device = device or next(model.parameters()).device
    x = build_color_sequence(
        color_index=color_index,
        num_colors=num_colors,
        seq_len=seq_len,
        input_duration=input_duration,
        device=device,
        dtype=dtype,
    )
    y = model(x)           # (1, T, O)
    return y.squeeze(0)    # (T, O)
