import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

torch.manual_seed(42); np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1. SimpleRNN vs LSTM vs GRU on Synthetic Memory Task (Recall t=0 signal at t=35)
print("\n--- Part 1: Synthetic Memory Task (T=35) ---")
X_mem = torch.randn(1200, 35, 1) * 0.2
y_mem = torch.randint(0, 2, (1200,))
X_mem[:, 0, 0] = torch.where(y_mem == 1, 2.0, -2.0)

tr_mem = DataLoader(TensorDataset(X_mem[:1000], y_mem[:1000]), batch_size=64, shuffle=True)
te_mem = DataLoader(TensorDataset(X_mem[1000:], y_mem[1000:]), batch_size=100)

class MemNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.rnn = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind](1, 24, batch_first=True)
        self.fc = nn.Linear(24, 2)
    def forward(self, x): return self.fc(self.rnn(x)[0][:, -1, :])

mem_curves = {}
for kind in ["RNN", "LSTM", "GRU"]:
    torch.manual_seed(42)
    m = MemNet(kind).to(device)
    opt = optim.Adam(m.parameters(), lr=5e-3)
    accs = []
    for _ in range(12):
        m.train()
        for xb, yb in tr_mem:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); nn.functional.cross_entropy(m(xb), yb).backward(); opt.step()
        m.eval()
        accs.append(sum((m(x.to(device)).argmax(1) == y.to(device)).sum().item() for x, y in te_mem) / 200 * 100)
    mem_curves[kind] = accs
    print(f"{kind:5s} -> Memory Recall Acc: {accs[-1]:.1f}%")

# 2. Vanishing / Exploding Gradients & Gradient Clipping
print("\n--- Part 2: Vanishing/Exploding Gradients & Clipping ---")
def track_grads(init_std, clip=None):
    torch.manual_seed(42)
    rnn = nn.RNN(1, 24, batch_first=True).to(device)
    for p in rnn.parameters(): nn.init.normal_(p, 0.0, init_std)
    fc = nn.Linear(24, 2).to(device)
    opt = optim.SGD(list(rnn.parameters()) + list(fc.parameters()), lr=0.01)
    x, y = torch.randn(32, 50, 1, device=device), torch.randint(0, 2, (32,), device=device)
    norms = []
    for _ in range(12):
        opt.zero_grad()
        nn.functional.cross_entropy(fc(rnn(x)[0][:, -1, :]), y).backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(rnn.parameters(), clip if clip else 1e9)))
        opt.step()
    return norms

vanish  = track_grads(0.05)
explode = track_grads(0.65)
clipped = track_grads(0.65, clip=1.0)
print(f"Vanishing Mean Norm: {np.mean(vanish):.2e} | Exploding Max Norm: {np.max(explode):.2e} | Clipped at: 1.0")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for k, v in mem_curves.items(): ax[0].plot(v, label=k)
ax[0].set_title("Part 1: Synthetic Memory Recall"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Acc (%)"); ax[0].legend(); ax[0].grid(True)
ax[1].semilogy(vanish, label="Vanishing (std=0.05)")
ax[1].semilogy(explode, label="Exploding (std=0.65)")
ax[1].semilogy(clipped, "--", label="Pre-Clip Norm (Clip=1.0)")
ax[1].set_title("Part 2: Gradient Norms (Log Scale)"); ax[1].set_xlabel("Step"); ax[1].legend(); ax[1].grid(True)
plt.tight_layout(); plt.savefig("p6_memory_gradients.png", dpi=150); plt.close()

# 3. Sentiment Classifier with Padding Masking + Stacked/Bidirectional LSTM
print("\n--- Part 3: Masked Sentiment Classifier Comparison ---")
X_s = torch.zeros(1500, 25, dtype=torch.long)
L_s = torch.randint(6, 26, (1500,))
y_s = torch.randint(0, 2, (1500,))
for i in range(1500):
    low, high = (2, 150) if y_s[i] == 1 else (151, 300)
    X_s[i, :L_s[i]] = torch.randint(low, high, (L_s[i],))

tr_s = DataLoader(TensorDataset(X_s[:1200], L_s[:1200], y_s[:1200]), batch_size=64, shuffle=True)
te_s = DataLoader(TensorDataset(X_s[1200:], L_s[1200:], y_s[1200:]), batch_size=100)

class MaskedSentiment(nn.Module):
    def __init__(self, layers=1, bidir=False):
        super().__init__()
        self.emb = nn.Embedding(302, 32, padding_idx=0)
        self.lstm = nn.LSTM(32, 32, num_layers=layers, bidirectional=bidir, batch_first=True)
        self.fc = nn.Linear(32 * (2 if bidir else 1), 2)
    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1).float()
        return self.fc((out * mask).sum(1) / mask.sum(1).clamp(min=1e-6))

models_cfg = [("1-Layer Uni-LSTM", 1, False), ("2-Layer Stacked LSTM", 2, False), ("2-Layer Stacked Bi-LSTM", 2, True)]
stats = []
for name, lyr, bi in models_cfg:
    torch.manual_seed(42)
    m = MaskedSentiment(lyr, bi).to(device)
    params = sum(p.numel() for p in m.parameters())
    opt = optim.Adam(m.parameters(), lr=3e-3)
    t0 = time.time()
    for _ in range(5):
        m.train()
        for xb, lb, yb in tr_s:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); nn.functional.cross_entropy(m(xb, lb), yb).backward(); opt.step()
    dt = time.time() - t0
    m.eval()
    acc = sum((m(xb.to(device), lb).argmax(1) == yb.to(device)).sum().item() for xb, lb, yb in te_s) / 300 * 100
    stats.append((name, acc, params, dt))
    print(f"{name:25s} | Acc: {acc:.1f}% | Params: {params:,} | Time: {dt:.2f}s")

plt.figure(figsize=(8, 3.8))
bars = plt.bar([s[0] for s in stats], [s[1] for s in stats], color=["#4C72B0", "#55A868", "#C44E52"])
for b, (_, acc, prm, dt) in zip(bars, stats):
    plt.text(b.get_x() + b.get_width()/2, acc + 1, f"{acc:.1f}%\n({prm:,} params, {dt:.2f}s)", ha="center", fontsize=8.5)
plt.ylim(50, 108); plt.ylabel("Test Accuracy (%)"); plt.title("Part 3: Masked Sentiment Classifier")
plt.grid(axis="y", ls="--", alpha=0.5); plt.tight_layout(); plt.savefig("p6_sentiment_comparison.png", dpi=150); plt.close()
print("Done! Saved p6_memory_gradients.png and p6_sentiment_comparison.png")