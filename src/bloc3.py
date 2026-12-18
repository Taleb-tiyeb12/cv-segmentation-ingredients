"""Bloc 3 : apprentissage profond (SegFormer, baseline U-Net).

Dataset + augmentations, constructeurs de modèles, boucle d'entraînement avec reprise
(checkpoints sur Drive), évaluation avec le même Evaluator que les Blocs 1 et 2.
"""
import os
import time
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------
def augment(img, msk, size=256):
    """Retournement, recadrage/zoom aléatoire, luminosité/contraste. (La teinte n'est pas
    modifiée : la couleur est un indice essentiel pour reconnaître un ingrédient.)"""
    if random.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1])
        msk = np.ascontiguousarray(msk[:, ::-1])
    if random.random() < 0.7:
        h = int(size * random.uniform(0.6, 1.0))
        w = int(size * random.uniform(0.6, 1.0))
        y0 = random.randint(0, size - h)
        x0 = random.randint(0, size - w)
        img = cv2.resize(img[y0:y0 + h, x0:x0 + w], (size, size), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(msk[y0:y0 + h, x0:x0 + w], (size, size), interpolation=cv2.INTER_NEAREST)
    if random.random() < 0.8:
        c = random.uniform(0.8, 1.2)
        b = random.uniform(-20, 20)
        img = np.clip((img.astype(np.float32) - 128.0) * c + 128.0 + b, 0, 255).astype(np.uint8)
    return img, msk


def normalize(img_uint8):
    """(H,W,3) uint8 -> (3,H,W) float32 normalisé ImageNet."""
    x = (img_uint8.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


class SegDataset(Dataset):
    def __init__(self, X, Y, idx, train=False):
        self.X, self.Y, self.idx, self.train = X, Y, list(idx), train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        img = np.asarray(self.X[i])
        msk = np.asarray(self.Y[i])
        if self.train:
            img, msk = augment(img, msk, img.shape[0])
        return torch.from_numpy(normalize(img)), torch.from_numpy(msk.astype(np.int64))


def class_weights(Y, idx, num_classes, power=0.3, n=500, seed=0):
    """Poids de classes doux : (fréquence)^-power, normalisés à moyenne 1.
    Compense en partie le déséquilibre sans sur-pondérer les classes très rares."""
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(idx), min(n, len(idx)), replace=False)
    cnt = np.zeros(num_classes, dtype=np.float64)
    for k in sel:
        cnt += np.bincount(np.asarray(Y[idx[k]]).ravel(), minlength=num_classes)
    freq = np.maximum(cnt / cnt.sum(), 1e-6)
    w = freq ** (-power)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------------
class Wrap(nn.Module):
    """Interface commune : image (B,3,H,W) -> logits (B,C,H,W) à la résolution de l'entrée."""

    def __init__(self, m, kind):
        super().__init__()
        self.m, self.kind = m, kind

    def forward(self, x):
        if self.kind == "segformer":
            out = self.m(pixel_values=x).logits           # résolution 1/4
            return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.m(x)


def build_segformer(names, checkpoint="nvidia/segformer-b0-finetuned-ade-512-512", pretrained=True):
    from transformers import SegformerForSemanticSegmentation, SegformerConfig
    id2label = {i: n for i, n in enumerate(names)}
    label2id = {n: i for i, n in enumerate(names)}
    if pretrained:
        m = SegformerForSemanticSegmentation.from_pretrained(
            checkpoint, num_labels=len(names), id2label=id2label, label2id=label2id,
            ignore_mismatched_sizes=True)                  # on remplace seulement la tête (12 classes)
    else:                                                  # mini-modèle aléatoire (tests sans internet)
        cfg = SegformerConfig(num_labels=len(names), hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1],
                              num_attention_heads=[1, 1, 2, 2], decoder_hidden_size=32,
                              id2label=id2label, label2id=label2id)
        m = SegformerForSemanticSegmentation(cfg)
    return Wrap(m, "segformer")


def build_unet(num_classes, encoder="resnet34", pretrained=True):
    import segmentation_models_pytorch as smp
    m = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                 in_channels=3, classes=num_classes)
    return Wrap(m, "unet")


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


# ----------------------------------------------------------------------------
# Évaluation
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_batches(model, X, idx, device, bs=32):
    model.eval()
    idx = list(idx)
    for s in range(0, len(idx), bs):
        sub = idx[s:s + bs]
        x = np.stack([normalize(np.asarray(X[i])) for i in sub])
        x = torch.from_numpy(x).to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(x)
        yield sub, logits.argmax(1).cpu().numpy().astype(np.uint8)


def evaluate(model, X, Y, idx, num_classes, device, bs=32):
    import common
    ev = common.Evaluator(num_classes)
    for sub, pred in predict_batches(model, X, idx, device, bs):
        for i, p in zip(sub, pred):
            ev.update(np.asarray(Y[i]), p)
    return ev


def predict_images(model, X, idx, device):
    out = {}
    for sub, pred in predict_batches(model, X, idx, device):
        for i, p in zip(sub, pred):
            out[i] = p
    return out


@torch.no_grad()
def measure_latency(model, X, device, n=100, warmup=10):
    """Temps moyen (ms) pour UNE image à la fois, passe avant + argmax."""
    model.eval()
    times = []
    for k in range(n + warmup):
        x = torch.from_numpy(normalize(np.asarray(X[k % len(X)])))[None].to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            model(x).argmax(1).cpu()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return float(np.mean(times[warmup:]) * 1000)


# ----------------------------------------------------------------------------
# Entraînement
# ----------------------------------------------------------------------------
def make_optimizer(model, lr, head_mult, wd):
    head, base = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if any(k in n for k in ("decode_head", "decoder", "segmentation_head")) else base).append(p)
    groups = [{"params": base, "lr": lr}]
    if head:
        groups.append({"params": head, "lr": lr * head_mult})
    return torch.optim.AdamW(groups, weight_decay=wd)


def train_model(model, name, X, Y, train_idx, val_idx, num_classes, ckpt_dir, epochs=15, bs=16,
                lr=6e-5, head_mult=10, wd=0.01, class_w=None, device="cuda", workers=2,
                resume=True, log=print):
    """Entraîne, valide à chaque époque, sauvegarde le dernier état (reprise) et le meilleur modèle
    (selon le mIoU de validation). Renvoie l'historique ; le modèle est rechargé avec ses meilleurs poids."""
    os.makedirs(ckpt_dir, exist_ok=True)
    last = os.path.join(ckpt_dir, f"{name}_last.pt")
    best = os.path.join(ckpt_dir, f"{name}_best.pt")
    model.to(device)

    dl = DataLoader(SegDataset(X, Y, train_idx, train=True), batch_size=bs, shuffle=True,
                    num_workers=workers, drop_last=len(train_idx) >= bs,
                    pin_memory=(device == "cuda"), persistent_workers=workers > 0)
    steps_total = max(1, epochs * len(dl))
    warm = min(100, steps_total // 10 + 1)
    opt = make_optimizer(model, lr, head_mult, wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / steps_total) ** 0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    crit = nn.CrossEntropyLoss(weight=None if class_w is None else class_w.to(device))

    state = dict(epoch=0, best=-1.0, history=[], elapsed=0.0)
    if resume and os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); state = ck["state"]
        log(f"[{name}] reprise à l'époque {state['epoch']}/{epochs}")

    t0 = time.time() - state["elapsed"]
    for ep in range(state["epoch"], epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(x)
            loss = crit(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        s = evaluate(model, X, Y, val_idx, num_classes, device).summary()
        rec = dict(epoch=ep + 1, loss=tot / max(n, 1), val_miou=s["miou_ingredients"],
                   val_food_bg=s["iou_food_vs_background"], val_f1=s["presence_f1"],
                   time_s=round(time.time() - t0, 1))
        state["history"].append(rec)
        state["epoch"] = ep + 1
        state["elapsed"] = rec["time_s"]
        if not np.isnan(rec["val_miou"]) and rec["val_miou"] > state["best"]:
            state["best"] = rec["val_miou"]
            torch.save(model.state_dict(), best)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), state=state), last)
        log(f"[{name}] ép. {ep + 1:>2}/{epochs}  perte {rec['loss']:.3f}  mIoU val {rec['val_miou']:.3f}  "
            f"aliment/fond {rec['val_food_bg']:.3f}  F1 {rec['val_f1']:.3f}  ({rec['time_s']:.0f}s)")

    if os.path.exists(best):
        model.load_state_dict(torch.load(best, map_location=device, weights_only=False))
    return state