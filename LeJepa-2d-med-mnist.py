# ==============================================================================
# Setup for Google Colab (Uncomment and run this line in a cell first)
# !pip install -q torch torchvision timm huggingface-hub tqdm
# ==============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import torchvision
import timm
import tqdm
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
import os
import gc
from torch.utils.data import random_split
from sklearn.metrics import confusion_matrix

# ------------------------------------------------------------------------------
# 1. Configuration (Replaces Hydra)
# ------------------------------------------------------------------------------
class Config:
    lamb = 0.02
    V = 4
    proj_dim = 16
    lr = 2e-3
    # Increased to 128! ConvNeXt is much more memory efficient than ViT.
    bs = 128
    # Increased to 100 to allow the learning rate schedule to properly warm up and decay.
    epochs = 10

# ------------------------------------------------------------------------------
# 2. Modules and Dataset
# ------------------------------------------------------------------------------
class SIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device="cuda")
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()

class ViTEncoder(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_small_patch8_224",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            img_size=128,
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)

class ConvNextEncoder(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = timm.create_model(
            "convnextv2_nano",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            # img_size is removed since ConvNeXt adapts dynamically to spatial dimensions
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)

class HFDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset, V=1):
        self.V = V
        self.ds = base_dataset

        self.aug = v2.Compose(
            [
                v2.RandomRotation(degrees=15),
                v2.RandomResizedCrop(128, scale=(0.5, 1.0)),
                #v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
                v2.RandomGrayscale(p=0.2),
                v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
                #v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
                v2.RandomHorizontalFlip(),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self.test = v2.Compose(
            [
                v2.Resize(128),
                v2.CenterCrop(128),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __getitem__(self, i):
        img, label = self.ds[i]
        img = img.convert("RGB")
        transform = self.aug if self.V > 1 else self.test
        return torch.stack([transform(img) for _ in range(self.V)]), label

    def __len__(self):
        return len(self.ds)

def save_model(net, probe, opt, scheduler, scaler, epoch, test_acc):
    model_state = {
        "net_state": net.state_dict(),
        "probe_state": probe.state_dict(),
        "optimizer_state": opt.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_test_acc": test_acc
    }

    torch.save(model_state, "model_state.pth")

# ------------------------------------------------------------------------------
# 3. Main Training Loop
# ------------------------------------------------------------------------------
def main():
    gc.collect()
    torch.cuda.empty_cache()

    cfg = Config()
    torch.manual_seed(0)

    print("Loading datasets...")
    full_ds = torchvision.datasets.ImageFolder(root='../../DATA512/dszyjka/dszyjka-med-mnist/')

    train_size = int(len(full_ds) * 0.8)
    test_size = len(full_ds) - train_size

    train_subset, test_subset = random_split(full_ds, [train_size, test_size])

    train_ds = HFDataset(train_subset, V=cfg.V)
    test_ds = HFDataset(test_subset, V=1)

    # Reduced num_workers slightly for Colab CPU bottleneck safety
    train = DataLoader(train_ds, batch_size=cfg.bs, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    # Reduced test batch size to avoid OOM during the evaluation loop
    test = DataLoader(test_ds, batch_size=128, num_workers=2, pin_memory=True)

    print("Initializing models...")
    # --- Architecture Selection ---
    # If using ViTEncoder, you MUST lower Config.bs to ~32 on a T4 GPU to avoid OOM
    # net = ViTEncoder(proj_dim=cfg.proj_dim).to("cuda")

    # ConvNeXt is much more memory efficient, works well with Config.bs = 128
    net = ConvNextEncoder(proj_dim=cfg.proj_dim).to("cuda")

    probe = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 6)).to("cuda")
    sigreg = SIGReg().to("cuda")

    # Optimizer and scheduler
    g1 = {"params": net.parameters(), "lr": cfg.lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])

    warmup_steps = len(train)
    total_steps = len(train) * cfg.epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=1e-3)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    scaler = GradScaler("cuda")
    best_test_acc = 0

    print(f"Starting training for {cfg.epochs} epochs...")
    # Training
    for epoch in range(cfg.epochs):
        net.train()
        probe.train()
        train_loss_accum = 0.0
        loop = tqdm.tqdm(train, desc=f"Epoch [{epoch+1}/{cfg.epochs}]", leave=False)

        for vs, y in loop:
            with autocast("cuda", dtype=torch.float16): # bfloat16
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)

                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)

                y_rep = y.repeat_interleave(cfg.V)
                yhat = probe(emb.detach())
                probe_loss = F.cross_entropy(yhat, y_rep)

                loss = lejepa_loss + probe_loss

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            # Update progress bar metrics
            train_loss_accum += loss.item()
            loop.set_postfix(
                LeJEPA=f"{lejepa_loss.item():.4f}",
                Probe=f"{probe_loss.item():.4f}"
            )

        # Evaluation
        net.eval()
        probe.eval()
        correct = 0
        with torch.inference_mode():
            for vs, y in test:
                vs = vs.to("cuda", non_blocking=True)
                y = y.to("cuda", non_blocking=True)
                with autocast("cuda", dtype=torch.float16):
                    out = net(vs)[0]
                    correct += (probe(out).argmax(1) == y).sum().item()

        test_acc = correct / len(test_ds)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            save_model(net, probe, opt, scheduler, scaler, epoch, test_acc)

        print(f"Epoch [{epoch+1}/{cfg.epochs}] Completed | Avg Train Loss: {train_loss_accum/len(train):.4f} | Test Acc: {test_acc*100:.2f}%")

if __name__ == "__main__":
    main()
