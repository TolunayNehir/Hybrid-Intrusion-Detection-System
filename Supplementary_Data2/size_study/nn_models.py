"""CNN and feature-grouped RNN of the prototype, copied from
vendored_repo/agents/classical_ml/{cnn_model,rnn_model}.py with the documented settings of
config/settings.py (same layer construction order, loss, optimiser, schedule and batch
order), without the dashboard and embedding code around them."""
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class CNNNet(nn.Module):
    def __init__(self, input_dim, conv1_out=16, conv2_out=32, fc_hidden=64, kernel_size=3):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(nn.Conv1d(1, conv1_out, kernel_size=kernel_size, padding=pad), nn.ReLU(), nn.MaxPool1d(2, 2),
                                  nn.Conv1d(conv1_out, conv2_out, kernel_size=kernel_size, padding=pad), nn.ReLU(), nn.MaxPool1d(2, 2))
        with torch.no_grad():
            flat = int(self.conv(torch.zeros(1, 1, input_dim)).numel())
        self.head = nn.Sequential(nn.Linear(flat, fc_hidden), nn.ReLU(), nn.Linear(fc_hidden, 1))

    def forward(self, x):
        return self.head(self.conv(x.unsqueeze(1)).flatten(1)).squeeze(-1)


class RNNNet(nn.Module):
    def __init__(self, input_dim, hidden_size=128, num_layers=2, dropout=0.25):
        super().__init__()
        g = min(8, input_dim)
        while input_dim % g != 0 and g > 1: g -= 1
        self.seq_len, self.per_step = g, input_dim // g
        self.rnn = nn.RNN(input_size=self.per_step, hidden_size=hidden_size, num_layers=num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0, nonlinearity="tanh")
        self.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(hidden_size, max(hidden_size // 2, 16)), nn.ReLU(inplace=True),
                                  nn.Linear(max(hidden_size // 2, 16), 1))

    def forward(self, x):
        out, _ = self.rnn(x.reshape(x.shape[0], self.seq_len, self.per_step))
        return self.head(out[:, -1, :]).squeeze(-1)


def train_cnn(X, y, seed, epochs=40, lr=0.001, batch_size=32):
    torch.manual_seed(seed); np.random.seed(seed)
    net = CNNNet(X.shape[1])
    Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y.astype(np.float32), dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=min(batch_size, len(X)), shuffle=True, drop_last=False)
    n_pos = max(float(y.sum()), 1.0); n_neg = max(float(len(y) - y.sum()), 1.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32))
    opt = optim.Adam(net.parameters(), lr=lr); net.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True); loss = crit(net(xb), yb); loss.backward(); opt.step()
    net.eval(); return net


def train_rnn(X, y, seed, epochs=40, lr=0.001, batch_size=32):
    torch.manual_seed(seed); np.random.seed(seed)
    net = RNNNet(X.shape[1])
    Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size, shuffle=True)
    n_neg = float((y == 0).sum()); n_pos = float((y == 1).sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32))
    opt = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = optim.lr_scheduler.StepLR(opt, step_size=max(epochs // 3, 10), gamma=0.5); net.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad(); loss = crit(net(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0); opt.step()
        sched.step()
    net.eval(); return net


def predict(net, X, chunk=8192):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), chunk):
            out.append(torch.sigmoid(net(torch.tensor(X[s:s + chunk], dtype=torch.float32))).numpy())
    return np.concatenate(out).astype(np.float64)
