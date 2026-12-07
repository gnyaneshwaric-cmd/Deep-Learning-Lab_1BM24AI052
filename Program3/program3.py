import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1. Data Augmentation & CIFAR-10 Subset (2,000 train, 500 test for speed)
mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

train_ds = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
test_ds  = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
train_ld = DataLoader(Subset(train_ds, range(2000)), batch_size=64, shuffle=True)
test_ld  = DataLoader(Subset(test_ds, range(500)), batch_size=128)

# 2. Plain vs Residual CNN (with Batch Normalization)
class SimpleCNN(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32))
        self.conv3 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.conv1(x)
        out = self.conv2(x)
        x = F.relu(out + x if self.residual else out)  # Residual skip connection
        x = F.max_pool2d(x, 2)
        x = self.conv3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)

def run_train(model, lr=1e-3, epochs=5):
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    accs = []
    for _ in range(epochs):
        model.train()
        for X, y in train_ld:
            X, y = X.to(device), y.to(device)
            opt.zero_grad(); F.cross_entropy(model(X), y).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            correct = sum((model(X.to(device)).argmax(1) == y.to(device)).sum().item() for X, y in test_ld)
        accs.append(correct / 500 * 100)
    return accs

plain_acc = run_train(SimpleCNN(residual=False).to(device))
res_cnn   = SimpleCNN(residual=True).to(device)
res_acc   = run_train(res_cnn)
print(f"Plain CNN Best Acc: {max(plain_acc):.1f}% | Residual CNN Best Acc: {max(res_acc):.1f}%")

# 3. Pretrained MobileNetV2: Frozen vs Partial Fine-Tuning
def build_mobilenet(unfreeze_top=False):
    m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for p in m.parameters(): p.requires_grad = False
    if unfreeze_top:
        for p in m.features[-2:].parameters(): p.requires_grad = True
    m.classifier[1] = nn.Linear(m.last_channel, 10)
    return m.to(device)

frozen_acc  = run_train(build_mobilenet(False), lr=1e-3, epochs=5)
partial_acc = run_train(build_mobilenet(True),  lr=5e-4, epochs=5)
print(f"Frozen MobileNetV2 Acc: {max(frozen_acc):.1f}% | Partial Fine-Tune Acc: {max(partial_acc):.1f}%")

# Plot Part 1 & Part 2 Comparisons
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(plain_acc, label="Plain CNN"); ax[0].plot(res_acc, label="Residual CNN")
ax[0].set_title("Plain vs Residual CNN"); ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Acc (%)"); ax[0].legend()
ax[1].plot(frozen_acc, label="Frozen Backbone"); ax[1].plot(partial_acc, label="Partial Fine-Tune")
ax[1].set_title("MobileNetV2 Transfer Learning"); ax[1].set_xlabel("Epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig("p3_comparisons.png", dpi=150); plt.close()

# 4. Feature Maps & Grad-CAM Visualization
res_cnn.eval()
img, label = test_ds[0]
inp = img.unsqueeze(0).to(device)

# Capture first conv feature maps & last conv gradients/activations
fmap, act, grad = {}, {}, {}
res_cnn.conv1.register_forward_hook(lambda m, i, o: fmap.update(v=o.detach().cpu()))
res_cnn.conv3[0].register_forward_hook(lambda m, i, o: act.update(v=o))
res_cnn.conv3[0].register_full_backward_hook(lambda m, gi, go: grad.update(v=go[0]))

out = res_cnn(inp)
pred = out.argmax(1).item()
res_cnn.zero_grad(); out[0, pred].backward()

weights = grad["v"].cpu().numpy()[0].mean(axis=(1, 2))
cam = np.maximum((weights[:, None, None] * act["v"].detach().cpu().numpy()[0]).sum(0), 0)
cam = (cam - cam.min()) / (cam.max() + 1e-8)
cam_up = F.interpolate(torch.tensor(cam)[None, None], size=(32, 32), mode="bilinear")[0, 0].numpy()

orig = np.clip(img.permute(1, 2, 0).numpy() * std + mean, 0, 1)
fig, ax = plt.subplots(1, 5, figsize=(11, 2.5))
ax[0].imshow(orig); ax[0].set_title(f"True: {test_ds.classes[label]}")
ax[1].imshow(orig); ax[1].imshow(cam_up, cmap="jet", alpha=0.5); ax[1].set_title(f"Grad-CAM: {test_ds.classes[pred]}")
for i in range(3):
    ax[i+2].imshow(fmap["v"][0, i], cmap="viridis"); ax[i+2].set_title(f"Feature Map {i+1}")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig("p3_gradcam_fmaps.png", dpi=150); plt.close()
print("Done! Saved p3_comparisons.png and p3_gradcam_fmaps.png")