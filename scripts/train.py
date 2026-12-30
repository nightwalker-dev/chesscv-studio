#!/usr/bin/env python3
"""Train the optional lightweight PyTorch piece-type CNN (BSD-3-Clause; no AGPL deps)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Tuple

from backend.recognition import PIECE_CLASSES


def _build_model(num_classes: int):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        nn.Linear(128 * 4, 128), nn.ReLU(inplace=True), nn.Linear(128, num_classes),
    )


def _scan(root: Path) -> List[Tuple[Path, int]]:
    out: List[Tuple[Path, int]] = []
    for idx, cls_name in enumerate(PIECE_CLASSES):
        d = root / cls_name
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                out.append((p, idx))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train optional PyTorch piece-type CNN")
    parser.add_argument("--data", default="datasets/my_board")
    parser.add_argument("--out", default="models/piece_cnn.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()

    try:
        import torch
        import torch.nn as nn
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
    except ImportError as exc:
        raise SystemExit("Install optional ML deps: pip install -e '.[ml]'") from exc

    items = _scan(Path(args.data))
    if len(items) < 32:
        raise SystemExit(f"Need at least 32 labeled images in {args.data}; found {len(items)}.")
    rng = random.Random(42)
    rng.shuffle(items)
    n_val = max(1, int(0.15 * len(items)))
    val_items, train_items = items[:n_val], items[n_val:]

    class _DS(Dataset):
        def __init__(self, pairs, tf):
            self.pairs, self.tf = pairs, tf
        def __len__(self):
            return len(self.pairs)
        def __getitem__(self, i):
            p, y = self.pairs[i]
            with Image.open(p) as im:
                return self.tf(im.convert("RGB")), y

    tr_tf = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
    ])
    va_tf = transforms.Compose([transforms.Resize((args.size, args.size)), transforms.ToTensor()])

    tr_dl = DataLoader(_DS(train_items, tr_tf), batch_size=args.batch_size, shuffle=True)
    va_dl = DataLoader(_DS(val_items, va_tf), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model = _build_model(len(PIECE_CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_acc, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        model.eval()
        ok = tot = 0
        with torch.inference_mode():
            for x, y in va_dl:
                x, y = x.to(device), y.to(device)
                ok += int((model(x).argmax(dim=1) == y).sum().item())
                tot += x.size(0)
        acc = ok / max(1, tot)
        print(f"Epoch {ep:02d}/{args.epochs} — val_acc={acc:.4f}")
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "classes": list(PIECE_CLASSES), "input_size": args.size, "val_acc": round(best_acc, 4)}, out)
    print(f"Saved weights to {out} (val_acc={best_acc:.4f})")


if __name__ == "__main__":
    main()
