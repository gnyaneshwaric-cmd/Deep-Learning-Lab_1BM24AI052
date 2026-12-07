import os, csv, random, re, urllib.request
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42); np.random.seed(42); random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1. Download Official AG News CSV directly (no 'datasets' package needed!)
os.makedirs("./data", exist_ok=True)
urls = {
    "train": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "test":  "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"
}
for split, url in urls.items():
    path = f"./data/ag_{split}.csv"
    if not os.path.exists(path):
        print(f"Downloading AG News {split}.csv...")
        urllib.request.urlretrieve(url, path)

def load_ag_csv(path, limit):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            labels.append(int(row[0]) - 1)  # 0: World, 1: Sports, 2: Business, 3: Sci/Tech
            texts.append(row[1] + " " + row[2])
    idx = np.random.permutation(len(labels))[:limit]
    return [texts[i] for i in idx], [labels[i] for i in idx]

tr_texts, tr_labels = load_ag_csv("./data/ag_train.csv", 5000)
te_texts, te_labels = load_ag_csv("./data/ag_test.csv", 1000)

# 2. Vocabulary, Tokenization & Spelling-Error Noise Generator
def tokenize(t): return re.findall(r"\b\w+\b", t.lower())

def add_typos(text, prob=0.2):
    out = []
    for w in text.split():
        if len(w) > 3 and random.random() < prob:
            i = random.randint(1, len(w) - 2)
            w = w[:i] + w[i+1] + w[i] + w[i+2:]
        out.append(w)
    return " ".join(out)

counts = Counter(w for t in tr_texts for w in tokenize(t))
vocab = {"<PAD>": 0, "<UNK>": 1}
for w, _ in counts.most_common(8000): vocab[w] = len(vocab)

def make_loader(texts, labels, typo_prob=0.0, shuffle=False):
    X = []
    for t in texts:
        if typo_prob > 0: t = add_typos(t, typo_prob)
        ids = [vocab.get(w, 1) for w in tokenize(t)[:45]]
        X.append(ids + [0] * (45 - len(ids)))
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(labels)), batch_size=64, shuffle=shuffle)

clean_tr = make_loader(tr_texts, tr_labels, typo_prob=0.0,  shuffle=True)
typo_tr  = make_loader(tr_texts, tr_labels, typo_prob=0.15, shuffle=True)
clean_te = make_loader(te_texts, te_labels, typo_prob=0.0)
typo_te  = make_loader(te_texts, te_labels, typo_prob=0.25)

# 3. Models: Mean-Pooled Baseline vs Multi-Kernel 1D CNN (+ Gated Extension)
class MeanPoolBaseline(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 64, padding_idx=0)
        self.fc = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))
    def forward(self, x):
        m = (x != 0).unsqueeze(-1).float()
        return self.fc((self.emb(x) * m).sum(1) / m.sum(1).clamp(min=1e-6))

class MultiKernelCNN(nn.Module):
    def __init__(self, V, gated=False):
        super().__init__()
        self.gated = gated
        self.emb = nn.Embedding(V, 64, padding_idx=0)
        ch = 96 if gated else 48
        self.convs = nn.ModuleList([nn.Conv1d(64, ch, k, padding=k//2) for k in (2, 3, 4)])
        self.fc = nn.Linear(48 * 3, 4)
    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        feats = []
        for conv in self.convs:
            c = conv(e)
            if self.gated:
                v, g = c.chunk(2, dim=1)
                c = v * torch.sigmoid(g)   # Student Extension: Gated Convolution
            else:
                c = torch.relu(c)
            feats.append(c.max(dim=2)[0])
        return self.fc(torch.cat(feats, dim=1))

# 4. Run Comparison & Ablation Study
def run_exp(model, train_ld, epochs=5):
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        model.train()
        for xb, yb in train_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); nn.functional.cross_entropy(model(xb), yb).backward(); opt.step()
    model.eval()
    acc = lambda ld: sum((model(x.to(device)).argmax(1) == y.to(device)).sum().item() for x, y in ld) / len(te_labels) * 100
    return acc(clean_te), acc(typo_te)

runs = [
    ("Mean-Pool Baseline",      MeanPoolBaseline(len(vocab)),         clean_tr),
    ("Multi-Kernel 1D CNN",     MultiKernelCNN(len(vocab), False),    clean_tr),
    ("+ Gated Conv (Ablation)", MultiKernelCNN(len(vocab), True),     clean_tr),
    ("+ Typo Aug (Ablation)",   MultiKernelCNN(len(vocab), False),    typo_tr),
    ("Full Extension (Both)",   MultiKernelCNN(len(vocab), True),     typo_tr),
]

names, c_accs, t_accs = [], [], []
for name, m, ld in runs:
    torch.manual_seed(42)
    ca, ta = run_exp(m, ld)
    names.append(name); c_accs.append(ca); t_accs.append(ta)
    print(f"{name:26s} | Clean Acc: {ca:.1f}% | Typo Test Acc: {ta:.1f}%")

x = np.arange(len(names))
plt.figure(figsize=(9, 4))
plt.bar(x - 0.18, c_accs, 0.35, label="Clean Test Acc (%)")
plt.bar(x + 0.18, t_accs, 0.35, label="Spelling-Error Test Acc (%)")
plt.xticks(x, names, rotation=15, ha="right"); plt.ylabel("Accuracy (%)"); plt.ylim(50, 95)
plt.title("Program 4: AG News 1D CNN & Extension Ablation"); plt.legend(); plt.grid(axis="y", ls="--", alpha=0.5)
plt.tight_layout(); plt.savefig("p4_agnews_ablation.png", dpi=150); plt.close()
print("Done! Saved p4_agnews_ablation.png")