import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Reproducibility & Device Setup
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# ==============================================================================
# PART 1: BATCH, STOCHASTIC, AND MINI-BATCH GRADIENT DESCENT (SMALL DATASET)
# ==============================================================================
print("--- PART 1: Gradient Descent Variants ---")
X_syn = np.linspace(-2, 2, 100).reshape(-1, 1)
y_syn = 3.0 * X_syn + 2.0 + np.random.randn(100, 1) * 0.5

def train_gd(X, y, mode="batch", lr=0.05, epochs=50, batch_size=16):
    w, b, n = 0.0, 0.0, len(X)
    losses = []
    step = n if mode == "batch" else (1 if mode == "sgd" else batch_size)
    for _ in range(epochs):
        idx = np.random.permutation(n)
        Xs, ys = X[idx], y[idx]
        for i in range(0, n, step):
            Xb, yb = Xs[i:i+step], ys[i:i+step]
            err = (Xb * w + b) - yb
            w -= lr * (2 / len(Xb)) * np.sum(Xb * err)
            b -= lr * (2 / len(Xb)) * np.sum(err)
        losses.append(np.mean((X * w + b - y) ** 2))
    return losses, w, b

loss_b, wb, bb = train_gd(X_syn, y_syn, "batch", lr=0.05, epochs=50)
loss_s, ws, bs = train_gd(X_syn, y_syn, "sgd", lr=0.01, epochs=50)
loss_m, wm, bm = train_gd(X_syn, y_syn, "minibatch", lr=0.05, epochs=50, batch_size=16)

print(f"Batch GD      -> Loss: {loss_b[-1]:.4f}, w={wb:.2f}, b={bb:.2f}")
print(f"Stochastic GD -> Loss: {loss_s[-1]:.4f}, w={ws:.2f}, b={bs:.2f}")
print(f"Mini-Batch GD -> Loss: {loss_m[-1]:.4f}, w={wm:.2f}, b={bm:.2f}\n")

plt.figure(figsize=(8, 4))
plt.plot(loss_b, label="Batch GD")
plt.plot(loss_s, label="Stochastic GD")
plt.plot(loss_m, label="Mini-Batch GD (bs=16)")
plt.title("Part 1: Gradient Descent Variants")
plt.xlabel("Epochs"); plt.ylabel("MSE Loss"); plt.legend(); plt.grid(True)
plt.tight_layout(); plt.savefig("part1_gd_variants.png", dpi=150); plt.close()

# ==============================================================================
# DATASET & MODEL ARCHITECTURES (FASHION-MNIST SUBSET)
# ==============================================================================
base_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
full_tr = datasets.FashionMNIST("./data", train=True, download=True, transform=base_tf)
full_va = datasets.FashionMNIST("./data", train=False, download=True, transform=base_tf)

train_loader = DataLoader(Subset(full_tr, range(4000)), batch_size=64, shuffle=True)
val_loader = DataLoader(Subset(full_va, range(1000)), batch_size=128, shuffle=False)

class PlainMLP(nn.Module):
    def __init__(self, dim=256, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, dim), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(dim, 10)
        )
    def forward(self, x): return self.net(x)

class ResBlock(nn.Module):
    def __init__(self, dim, drop=0.0):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, dim))
        self.relu = nn.ReLU()
    def forward(self, x): return self.relu(self.fc(x) + x)

class ResidualMLP(nn.Module):
    def __init__(self, dim=256, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, dim), nn.ReLU(),
            ResBlock(dim, drop), ResBlock(dim, drop), nn.Linear(dim, 10)
        )
    def forward(self, x): return self.net(x)

def run_train(model, tr_ld, va_ld, opt, sched=None, epochs=15, patience=None):
    crit = nn.CrossEntropyLoss()
    hist = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
    best_loss, wait = float("inf"), 0
    for ep in range(epochs):
        model.train()
        tl, tc, tt = 0.0, 0, 0
        for X, y in tr_ld:
            X, y = X.to(device), y.to(device)
            opt.zero_grad()
            out = model(X)
            loss = crit(out, y)
            loss.backward(); opt.step()
            tl += loss.item() * len(X); tc += (out.argmax(1) == y).sum().item(); tt += len(X)
        if sched: sched.step()

        model.eval()
        vl, vc, vt = 0.0, 0, 0
        with torch.no_grad():
            for X, y in va_ld:
                X, y = X.to(device), y.to(device)
                out = model(X)
                vl += crit(out, y).item() * len(X); vc += (out.argmax(1) == y).sum().item(); vt += len(X)

        hist["tr_loss"].append(tl/tt); hist["va_loss"].append(vl/vt)
        hist["tr_acc"].append(tc/tt);  hist["va_acc"].append(vc/vt)

        if patience:
            if vl/vt < best_loss: best_loss, wait = vl/vt, 0
            else:
                wait += 1
                if wait >= patience:
                    print(f"  [Early stopping at epoch {ep+1}]")
                    break
    return hist

# ==============================================================================
# PART 2: MOMENTUM VS ADAPTIVE OPTIMIZERS & CONSTANT VS SCHEDULED LR
# ==============================================================================
print("--- PART 2: Optimizers & LR Schedules ---")
opt_configs = [
    ("SGD+Mom (Const)",   lambda m: optim.SGD(m.parameters(), lr=0.01, momentum=0.9), None),
    ("SGD+Mom (StepLR)",  lambda m: optim.SGD(m.parameters(), lr=0.02, momentum=0.9), lambda o: optim.lr_scheduler.StepLR(o, 5, 0.5)),
    ("Adam (Const)",      lambda m: optim.Adam(m.parameters(), lr=0.001), None),
    ("Adam (CosineLR)",   lambda m: optim.Adam(m.parameters(), lr=0.002), lambda o: optim.lr_scheduler.CosineAnnealingLR(o, 15)),
]

plt.figure(figsize=(8, 4))
for name, opt_fn, sch_fn in opt_configs:
    torch.manual_seed(42)
    m = PlainMLP(128).to(device)
    o = opt_fn(m)
    h = run_train(m, train_loader, val_loader, o, sch_fn(o) if sch_fn else None, epochs=15)
    print(f"{name:20s} -> Best Val Acc: {max(h['va_acc'])*100:.2f}%")
    plt.plot(h["va_acc"], label=name)

plt.title("Part 2: Optimizers & LR Schedules"); plt.xlabel("Epochs"); plt.ylabel("Val Acc")
plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig("part2_optimizers_lr.png", dpi=150); plt.close()
print()

# ==============================================================================
# PART 3: OVERFITTING, DROPOUT, L2, DATA AUGMENTATION & EARLY STOPPING
# ==============================================================================
print("--- PART 3: Overfitting & Regularization ---")
aug_tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
aug_loader = DataLoader(Subset(datasets.FashionMNIST("./data", train=True, download=True, transform=aug_tf), range(4000)), batch_size=64, shuffle=True)

reg_runs = [
    ("Overfit (None)",   512, 0.0, 0.0,  train_loader, None),
    ("Dropout (0.4)",    512, 0.4, 0.0,  train_loader, None),
    ("L2 Reg (1e-3)",    512, 0.0, 1e-3, train_loader, None),
    ("Data Augment",     512, 0.0, 0.0,  aug_loader,   None),
    ("Combined+EarlySt", 512, 0.3, 5e-4, aug_loader,   4),
]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for label, dim, drop, wd, ld, pat in reg_runs:
    torch.manual_seed(42)
    m = PlainMLP(dim, drop).to(device)
    h = run_train(m, ld, val_loader, optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd), epochs=25, patience=pat)
    print(f"{label:18s} -> Train Acc: {h['tr_acc'][-1]*100:.2f}%, Val Acc: {h['va_acc'][-1]*100:.2f}%")
    if label == "Overfit (None)": ax[0].plot(h["tr_loss"], "--", label="Overfit Train")
    ax[0].plot(h["va_loss"], label=f"{label} Val")
    ax[1].plot(h["va_acc"], label=label)

ax[0].set_title("Part 3: Loss"); ax[0].set_xlabel("Epochs"); ax[0].legend(); ax[0].grid(True)
ax[1].set_title("Part 3: Val Accuracy"); ax[1].set_xlabel("Epochs"); ax[1].legend(); ax[1].grid(True)
plt.tight_layout(); plt.savefig("part3_regularization.png", dpi=150); plt.close()
print()

# ==============================================================================
# PART 4: PLAIN MLP VS RESIDUAL MLP UNDER CONTROLLED CONDITIONS
# ==============================================================================
print("--- PART 4: Plain MLP vs. Residual MLP ---")
torch.manual_seed(42); m_plain = PlainMLP(256, 0.2).to(device)
h_plain = run_train(m_plain, train_loader, val_loader, optim.Adam(m_plain.parameters(), lr=1e-3), epochs=20)

torch.manual_seed(42); m_res = ResidualMLP(256, 0.2).to(device)
h_res = run_train(m_res, train_loader, val_loader, optim.Adam(m_res.parameters(), lr=1e-3), epochs=20)

print(f"Plain MLP    -> Best Val Acc: {max(h_plain['va_acc'])*100:.2f}%, Final Train Loss: {h_plain['tr_loss'][-1]:.4f}")
print(f"Residual MLP -> Best Val Acc: {max(h_res['va_acc'])*100:.2f}%, Final Train Loss: {h_res['tr_loss'][-1]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(h_plain["tr_loss"], label="Plain Train Loss"); ax[0].plot(h_res["tr_loss"], label="Residual Train Loss")
ax[0].set_title("Part 4: Controlled Train Loss"); ax[0].legend(); ax[0].grid(True)
ax[1].plot(h_plain["va_acc"], label="Plain Val Acc"); ax[1].plot(h_res["va_acc"], label="Residual Val Acc")
ax[1].set_title("Part 4: Controlled Val Acc"); ax[1].legend(); ax[1].grid(True)
plt.tight_layout(); plt.savefig("part4_plain_vs_resnet.png", dpi=150); plt.close()
print("\nDone! All 4 plots saved.")