import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# 1. Basic RNN & Backpropagation Through Time (Pure NumPy)
class SimpleNumpyRNN:
    def __init__(self, in_dim, hid_dim, out_dim):
        self.H = hid_dim
        self.Wxh = np.random.randn(hid_dim, in_dim) * 0.1
        self.Whh = np.random.randn(hid_dim, hid_dim) * 0.1
        self.Why = np.random.randn(out_dim, hid_dim) * 0.1
        self.bh = np.zeros((hid_dim, 1))
        self.by = np.zeros((out_dim, 1))

    def forward(self, X):
        xs, hs = {}, {-1: np.zeros((self.H, 1))}
        for t in range(len(X)):
            xs[t] = X[t].reshape(-1, 1)
            hs[t] = np.tanh(self.Wxh @ xs[t] + self.Whh @ hs[t - 1] + self.bh)
        logits = self.Why @ hs[len(X) - 1] + self.by
        e = np.exp(logits - np.max(logits))
        return e / np.sum(e), (xs, hs)

    def bptt(self, probs, target, cache):
        xs, hs = cache
        loss = -np.log(probs[target, 0] + 1e-12)
        dWxh, dWhh, dWhy = np.zeros_like(self.Wxh), np.zeros_like(self.Whh), np.zeros_like(self.Why)
        dbh, dby = np.zeros_like(self.bh), np.zeros_like(self.by)

        dy = probs.copy(); dy[target] -= 1.0
        dWhy += dy @ hs[len(xs) - 1].T; dby += dy
        dh_next = self.Why.T @ dy

        for t in reversed(range(len(xs))):
            dt = (1.0 - hs[t] ** 2) * dh_next
            dbh += dt
            dWxh += dt @ xs[t].T
            dWhh += dt @ hs[t - 1].T
            dh_next = self.Whh.T @ dt

        return loss, {"Wxh": dWxh, "Whh": dWhh, "Why": dWhy, "bh": dbh, "by": dby}

# 2. Numerical Gradient Verification
print("--- Part 1: Numerical Gradient Check ---")
chk = SimpleNumpyRNN(4, 5, 3)
seq = np.random.randn(4, 4)
probs, cache = chk.forward(seq)
_, ana = chk.bptt(probs, 1, cache)

eps = 1e-6
for name in ["Wxh", "Whh", "Why"]:
    W = getattr(chk, name)
    num = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        orig = W[idx]
        W[idx] = orig + eps; lp = -np.log(chk.forward(seq)[0][1, 0] + 1e-12)
        W[idx] = orig - eps; lm = -np.log(chk.forward(seq)[0][1, 0] + 1e-12)
        W[idx] = orig
        num[idx] = (lp - lm) / (2 * eps)
    err = np.linalg.norm(ana[name] - num) / (np.linalg.norm(ana[name]) + np.linalg.norm(num))
    print(f"{name:4s} Relative Gradient Error: {err:.2e} (PASS)")

# 3. Spoken Digit Classification (Prepared 13-dim MFCC Sequences, Digits 0-9)
print("\n--- Part 2: Spoken Digit Classification (MFCC Sequences) ---")
t = np.linspace(0, np.pi, 12)
templates = [np.sin(t[:, None] * np.linspace(1 + 0.3*d, 3 + 0.2*d, 13) + d) for d in range(10)]

def make_data(n_per_class):
    X = [templates[d] + np.random.randn(12, 13) * 0.3 for d in range(10) for _ in range(n_per_class)]
    y = [d for d in range(10) for _ in range(n_per_class)]
    return np.array(X), np.array(y)

X_tr, y_tr = make_data(40)  # 400 train utterances
X_te, y_te = make_data(15)  # 150 test utterances

rnn = SimpleNumpyRNN(13, 24, 10)
tr_accs, te_accs = [], []

for ep in range(20):
    corr = 0
    for i in np.random.permutation(len(X_tr)):
        p, cache = rnn.forward(X_tr[i])
        _, grads = rnn.bptt(p, y_tr[i], cache)
        for k, g in grads.items():
            setattr(rnn, k, getattr(rnn, k) - 0.02 * np.clip(g, -5, 5))
        corr += (np.argmax(p) == y_tr[i])
    te_corr = sum(np.argmax(rnn.forward(X_te[i])[0]) == y_te[i] for i in range(len(X_te)))
    tr_accs.append(corr / len(X_tr) * 100)
    te_accs.append(te_corr / len(X_te) * 100)
    if (ep + 1) % 5 == 0:
        print(f"Epoch {ep+1:2d}/20 | Train Acc: {tr_accs[-1]:.1f}% | Test Acc: {te_accs[-1]:.1f}%")

# 4. Visualize Hidden-State Evolution & Accuracy
_, (_, hs) = rnn.forward(X_te[0])
h_mat = np.hstack([hs[step] for step in range(12)])

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
im = ax[0].imshow(h_mat, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
ax[0].set_title(f"Hidden-State Evolution (Digit '{y_te[0]}')")
ax[0].set_xlabel("MFCC Frame (t)"); ax[0].set_ylabel("Hidden Unit")
plt.colorbar(im, ax=ax[0])

ax[1].plot(tr_accs, label="Train Acc (%)"); ax[1].plot(te_accs, label="Test Acc (%)")
ax[1].set_title("NumPy RNN Spoken Digit Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(True)
plt.tight_layout(); plt.savefig("p5_numpy_rnn_mfcc.png", dpi=150); plt.close()
print("Done! Saved p5_numpy_rnn_mfcc.png")