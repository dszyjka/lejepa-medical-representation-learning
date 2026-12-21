# ==============================================================================
# Setup for Google Colab (Uncomment and run this line in a cell first)
# !pip install -q torch torchvision timm huggingface-hub tqdm
# ==============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split, TensorDataset, DataLoader
from torchvision.transforms import v2
import torchvision
import timm
import tqdm
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torchvision.ops import MLP
import os
import gc
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import numpy as np
import joblib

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

    def forward(self, x: torch.Tensor):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)

class ConvNextEncoder(nn.Module):
    def __init__(self, proj_dim=128, in_chans=3):
        super().__init__()
        self.backbone = timm.create_model(
            "convnextv2_nano",
            pretrained=False,
            num_classes=512,
            drop_path_rate=0.1,
            in_chans=in_chans
            # img_size is removed since ConvNeXt adapts dynamically to spatial dimensions
        )
        self.proj = MLP(512, [2048, 2048, proj_dim], norm_layer=nn.BatchNorm1d)

    def forward(self, x):
        N, V = x.shape[:2]
        emb = self.backbone(x.flatten(0, 1))
        return emb, self.proj(emb).reshape(N, V, -1).transpose(0, 1)

class PCADataset(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds
        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        if not isinstance(img, torch.Tensor):
            img = self.transform(img)
        return img.flatten(0), label

    def __len__(self):
        return len(self.ds)
    
class PCAEmbeddingsClf:
    cfg = Config()

    def __init__(self, train_ds, test_ds, out_dim=512, num_classes=6):
        self.out_dim = out_dim
        self.num_classes = num_classes

        train_pca_ds = PCADataset(train_ds)
        test_pca_ds = PCADataset(test_ds)

        x_train, y_train = self._extract_flat_data(train_pca_ds)
        x_test, y_test = self._extract_flat_data(test_pca_ds)

        self.sc = StandardScaler()
        x_train_scaled = self.sc.fit_transform(x_train)
        x_test_scaled = self.sc.transform(x_test)

        self.pca = PCA(n_components=out_dim)
        train_embs = self.pca.fit_transform(x_train_scaled)
        test_embs = self.pca.transform(x_test_scaled)

        self.train_loader = DataLoader(
            TensorDataset(torch.from_numpy(train_embs).float(), torch.tensor(y_train)),
            batch_size=PCAEmbeddingsClf.cfg.bs,
            num_workers=2,
            shuffle=True,
            pin_memory=True)

        self.test_loader = DataLoader(
            TensorDataset(torch.from_numpy(test_embs).float(), torch.tensor(y_test)),
            batch_size=128,
            num_workers=2,
            pin_memory=True)

    def _extract_flat_data(self, dataset):
        loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=2)
        xs, ys = [], []

        for x, y in loader:
            xs.append(x.numpy())
            ys.append(y.numpy())

        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    def create_embeddings(self, x):
        x = x.flatten(1)
        x_scaled = self.sc.transform(x)
        emb = self.pca.transform(x_scaled)
        return emb

    def train(self, probe: nn.Module, save_file):
        best_loss = np.inf

        opt = torch.optim.AdamW(probe.parameters(), 1e-3, weight_decay=1e-7)

        for epoch in range(PCAEmbeddingsClf.cfg.epochs):
            probe.train()
            running_loss = 0.0
            loop = tqdm.tqdm(
                self.train_loader,
                desc=f"Epoch [{epoch+1}/{PCAEmbeddingsClf.cfg.epochs}]",
                leave=False)

            for embs, y in loop:
                embs = embs.to("cuda")
                y = y.to("cuda")

                y_pred = probe(embs)
                loss = F.cross_entropy(y_pred, y)

                opt.zero_grad()
                loss.backward()
                opt.step()

                running_loss += loss.item()

            correct = 0
            probe.eval()
            with torch.inference_mode():
                for embs, y in self.test_loader:
                    embs = embs.to("cuda")
                    y = y.to("cuda")

                    correct += (probe(embs).argmax(1) == y).sum().item()

            test_acc = correct / len(self.test_loader.dataset)

            if running_loss < best_loss:
                best_loss = running_loss
                self.save(probe, opt, epoch, test_acc, save_file)

            print(
                f"Epoch [{epoch+1}/{PCAEmbeddingsClf.cfg.epochs}] \
Completed | Avg Train Loss: {running_loss/len(self.train_loader):.4f} \
| Test Acc: {test_acc*100:.2f}%")

    def save(self, probe, opt, epoch, test_acc, filename):
        joblib.dump(
            {
                "pca": self.pca,
                "scaler": self.sc,
            },
            f"PCA_STATE_{filename}.joblib",
        )

        probe_state = {
            "probe_state" : probe.state_dict(),
            "optimizer_state" : opt.state_dict(),
            "epoch": epoch,
            "best_test_acc": test_acc
        }

        torch.save(probe_state, f"{filename}.pth")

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

    torch.save(model_state, "LeJEPA_model_state.pth")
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

    print("Initializing PCA model and probes")
    pca_model =  PCAEmbeddingsClf(train_subset, test_subset, 512, 6)

    pca_linear_probe = nn.Linear(pca_model.out_dim, pca_model.num_classes).to("cuda")

    pca_non_linear_probe = nn.Sequential(
        nn.Linear(pca_model.out_dim, 128),
        nn.ReLU(),
        nn.Linear(128, pca_model.num_classes)
        ).to("cuda")


    print("Train linear probe for PCA")
    pca_model.train(pca_linear_probe, "pca_with_linear_probe")
    print("Train non-linear probe for PCA")
    pca_model.train(pca_non_linear_probe, "pca_with_non_linear_probe")

    # ConvNeXt is much more memory efficient, works well with Config.bs = 128
    net = ConvNextEncoder(proj_dim=cfg.proj_dim, in_chans=1).to("cuda")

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

        print(
            f"Epoch [{epoch+1}/{cfg.epochs}] Completed | \
Avg Train Loss: {train_loss_accum/len(train):.4f} | Test Acc: {test_acc*100:.2f}%")

if __name__ == "__main__":
    main()
