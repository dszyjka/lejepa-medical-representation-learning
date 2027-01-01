import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import tqdm
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)


def compute_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    acc = accuracy_score(labels, preds)

    return {
        "auroc": roc_auc_score(labels, probs),
        "pr_auc": average_precision_score(labels, probs),
        "f1": f1_score(labels, preds, zero_division=0),
        "sens": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "spec": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "accuracy": acc,
    }


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    running_loss = 0.0
    grad_norm_sum = 0.0
    total_samples = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.float().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.probe.parameters(), max_norm=1.0)
        optimizer.step()

        grad_norm_sum += grad_norm.item()

        batch_size = x.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    scheduler.step()

    return running_loss / total_samples, grad_norm_sum / len(loader)


@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_probs, all_labels = [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.float().to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y_dev)

        batch_size = x.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        probs = torch.sigmoid(logits).float().cpu().numpy().ravel()
        all_probs.append(probs)
        all_labels.append(y.cpu().numpy().ravel())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    metrics = compute_metrics(all_labels, all_probs)

    return running_loss / total_samples, metrics

@torch.inference_mode()
def evaluate_test_set(
    model,
    loader,
    device,
    threshold: float = 0.5,
    class_names: tuple[str, str] = ("Negative (0)", "Positive (1)"),
    draw_plt=True
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_labels = [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)

        probs = torch.sigmoid(logits).float().cpu().numpy().ravel()
        all_probs.append(probs)
        all_labels.append(y.cpu().numpy().ravel().astype(int))

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    preds = (all_probs >= threshold).astype(int)

    auroc = roc_auc_score(all_labels, all_probs)
    pr_auc = average_precision_score(all_labels, all_probs)

    print(f"Test AUROC : {auroc:.4f}")
    print(f"Test PR-AUC: {pr_auc:.4f}")
    print("-" * 55)
    print(
        classification_report(
            all_labels,
            preds,
            labels=[0, 1],
            target_names=list(class_names),
            digits=4,
            zero_division=0,
        )
    )
    
    if draw_plt:
        cm = confusion_matrix(all_labels, preds, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(class_names))
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"Macierz pomyłek (próg = {threshold:.2f})")
        plt.tight_layout()
        plt.show()

    return all_labels, all_probs

def train_model(
        model,
        epochs,
        train_loader,
        val_loader,
        criterion,
        optimizer, 
        scheduler,
        device,
        logging=None
):
    history = {
    "train_loss": [], "val_loss": [],
    "auroc": [], "pr_auc": [], "grad_norm": [],
    "f1": [], "sens": [], "spec": [], "accuracy": []
    }

    best_auroc = 0.0
    best_val_loss = np.inf
    best_probe_weights = None
    logs = ''

    table = f"{'Ep':>3} | {'TrLoss':>7} | {'VaLoss':>7} | {'AUROC':>6} | \
{'PR-AUC':>6} | {'F1':>6} | {'Sens':>6} | {'Spec':>6} | {'ValAcc':>6}"
    lines = "-" * 82

    print(table)
    print(lines)
    
    if logging is not None:
        logs += table + '\n'
        logs += lines + '\n'

    for epoch in range(1, epochs + 1):
        train_loss, avg_grad_norm = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device
        )
        val_loss, metrics = evaluate(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["grad_norm"].append(avg_grad_norm)
        history["val_loss"].append(val_loss)
        for k, v in metrics.items():
            history[k].append(v)

        marker = ""
        if metrics["auroc"] > best_auroc:
            best_auroc = metrics['auroc']
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_probe_weights = {
                k: v.detach().cpu().clone()
                for k, v in model.probe.state_dict().items()
                }
            marker = " *"

        epoch_results = f"{epoch:>3} | {train_loss:>7.4f} | {val_loss:>7.4f} | \
{metrics['auroc']:>6.4f} | {metrics['pr_auc']:>6.4f} | \
{metrics['f1']:>6.4f} | {metrics['sens']:>6.4f} | {metrics['spec']:>6.4f} | \
{metrics['accuracy']:>6.4f}{marker}"

        print(epoch_results)
        
        if logging is not None:
            logs += epoch_results + '\n'
            
    if logging is not None:
        with open(logging['filename'], 'w', encoding='utf-8') as file:
            file.write(logs)

    return history, best_probe_weights, best_auroc

def save_LeJEPA(net, probe, opt, scheduler, scaler, epoch, test_acc, filename):
    model_state = {
        "net_state": net.state_dict(),
        "probe_state": probe.state_dict(),
        "optimizer_state": opt.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_test_acc": test_acc
    }

    torch.save(model_state, filename)

def train_LeJEPA(
    net,
    sigreg,
    probe,
    train_loader,
    val_loader,
    epochs,
    lr,
    eta_min,
    lamb,
    filename,
    logging=None
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    g1 = {"params": net.parameters(), "lr": lr, "weight_decay": 5e-2}
    g2 = {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
    opt = torch.optim.AdamW([g1, g2])
    
    warmup_steps = len(train_loader)
    total_steps = len(train_loader) * epochs
    s1 = LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=total_steps - warmup_steps, eta_min=eta_min)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])
    
    scaler = GradScaler(device.type, enabled=(device.type == 'cuda'))
 
    logs = ''
    best_val_acc = 0
    best_test_auroc = 0
    best_val_loss = np.inf
    print(f"Starting training for {epochs} epochs...")
    # Training
    for epoch in range(epochs):
        net.train()
        probe.train()
        train_loss_accum = 0.0
        loop = tqdm.tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=False)
    
        for vs, y in loop:
            with autocast(device.type, dtype=torch.float16): # bfloat16
                vs = vs.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
    
                emb, proj = net(vs)
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * lamb + inv_loss * (1 - lamb)
    
                y_rep = y.repeat_interleave(vs.size(1)).float()
                yhat = probe(emb.detach()).squeeze(-1)
                probe_loss = F.binary_cross_entropy_with_logits(yhat, y_rep)
    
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
            
        if logging is not None:
            logs += '\n' + str(loop)
    
        # Evaluation
        net.eval()
        probe.eval()
        correct = 0
        total_samples = 0.0
        val_loss_accum = 0.0
        all_probs = []
        all_targets = []
        all_preds = []
        with torch.inference_mode():
            for vs, y in val_loader:
                vs = vs.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with autocast(device.type, dtype=torch.float16):
                    emb = net(vs)[0]
                    logits = probe(emb).view(vs.size(0), vs.size(1))
                    probs = torch.sigmoid(logits).mean(dim=1)
                    val_loss = F.binary_cross_entropy_with_logits(
                    logits.mean(dim=1), y.float()
                )

                preds = (probs >= 0.5).long()
                correct += (preds == y.long()).sum().item()
                batch_size = vs.size(0)
                total_samples += batch_size
                val_loss_accum += val_loss.item() * batch_size

                all_probs.append(probs.cpu())
                all_targets.append(y.cpu())
                all_preds.append(preds.cpu())

        y_probs = torch.cat(all_probs).numpy()
        y_true = torch.cat(all_targets).numpy()
        y_preds = torch.cat(all_preds).numpy()

        val_auroc = roc_auc_score(y_true, y_probs)
        
        classes = {0: 'Healthy', 1: 'Emphysema'}
        predicted_classes, counts = np.unique(y_preds, return_counts=True)
        for cls, count in zip(predicted_classes, counts):
            print(f'{classes[cls]}: {count}')

        val_acc = correct / total_samples
        avg_val_loss = val_loss_accum / total_samples
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
        #if val_acc > best_val_acc:
        #if test_auroc > best_test_auroc:
            #best_val_acc = val_acc
            #best_test_auroc = test_auroc
            save_LeJEPA(net, probe, opt, scheduler, scaler, epoch, val_acc, filename)
    
        epoch_results = f"Epoch [{epoch+1}/{epochs}] Completed | \
Avg Train Loss: {train_loss_accum/len(train_loader):.4f} \
| Val Acc: {val_acc*100:.2f}% | Val AUROC: {val_auroc}"

        print(epoch_results)
        if logging is not None:
            logs += '\n' + epoch_results
    
    if logging is not None:
        with open(logging['filename'], 'w', encoding='utf-8') as file:
            file.write(logs)

def evaluate_LeJEPA(
    net, probe, test_loader, device, class_names, threshold=0.5, draw_plt=True
):
    net.eval()
    probe.eval()

    all_probs = []
    all_targets = []

    with torch.inference_mode():
        for vs, y in test_loader:
            vs = vs.to(device, non_blocking=True)
            batch_size = vs.size(0)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                emb = net(vs)[0]
                logits = probe(emb).view(batch_size, vs.size(1))
                probs = torch.sigmoid(logits).mean(dim=1)

            all_probs.append(probs.cpu())
            all_targets.append(y.cpu())

    y_probs = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_targets).numpy()
    y_pred = (y_probs >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    auroc = roc_auc_score(y_true, y_probs)
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    
    if draw_plt:
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(class_names))
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(f"Macierz pomyłek (próg = {threshold:.2f})")
        plt.tight_layout()
        plt.show()

    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Czułość (Recall dla klasy 1)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Swoistość

    print(f"Accuracy:    {acc * 100:.2f}%")
    print(f"AUROC:       {auroc:.4f}")
    print(f"Sensitivity: {sensitivity * 100:.2f}% (correctly detected disease)")
    print(f"Specificity: {specificity * 100:.2f}% (correctly diagnosed as healthy)")

    return y_probs, y_pred, y_true
