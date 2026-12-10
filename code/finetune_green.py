import argparse
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from metric import psnr as calc_psnr, ssim as calc_ssim
from model import GreenDEANet


def pad_img(x: torch.Tensor, patch_size: int = 4) -> torch.Tensor:
    _, _, h, w = x.size()
    mod_h = (patch_size - h % patch_size) % patch_size
    mod_w = (patch_size - w % patch_size) % patch_size
    return F.pad(x, (0, mod_w, 0, mod_h), "reflect")


class PairedDehazeDataset(Dataset):
    def __init__(self, pairs, crop_size=256, train=True):
        self.pairs = pairs
        self.crop_size = crop_size
        self.train = train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        hazy_path, clear_path = self.pairs[idx]
        hazy = Image.open(hazy_path).convert("RGB")
        clear = Image.open(clear_path).convert("RGB")

        if self.train and self.crop_size > 0:
            w, h = hazy.size
            cs = self.crop_size
            if w >= cs and h >= cs:
                x0 = random.randint(0, w - cs)
                y0 = random.randint(0, h - cs)
                hazy = hazy.crop((x0, y0, x0 + cs, y0 + cs))
                clear = clear.crop((x0, y0, x0 + cs, y0 + cs))
            if random.random() < 0.5:
                hazy = hazy.transpose(Image.FLIP_LEFT_RIGHT)
                clear = clear.transpose(Image.FLIP_LEFT_RIGHT)

        return to_tensor(hazy), to_tensor(clear)


def discover_pairs(data_dir: str):
    if not data_dir:
        found = glob.glob("/kaggle/input/**/hazy", recursive=True)
        if not found:
            raise FileNotFoundError("Could not auto-detect hazy folder under /kaggle/input. Pass --data_dir.")
        data_dir = os.path.dirname(found[0])

    hazy_dir = os.path.join(data_dir, "hazy")
    clear_dir = os.path.join(data_dir, "clear")
    exts = {".png", ".jpg", ".jpeg", ".bmp"}

    clear_map = {}
    for f in os.listdir(clear_dir):
        stem, ext = os.path.splitext(f)
        if ext.lower() in exts:
            clear_map[stem] = os.path.join(clear_dir, f)

    pairs = []
    for f in sorted(os.listdir(hazy_dir)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in exts:
            continue
        key = stem.split("_")[0]
        if key in clear_map:
            pairs.append((os.path.join(hazy_dir, f), clear_map[key]))
    return pairs


@torch.no_grad()
def evaluate(model, pairs, device):
    model.eval()
    psnrs, ssims = [], []
    for hazy_path, clear_path in pairs:
        hazy = Image.open(hazy_path).convert("RGB")
        clear = Image.open(clear_path).convert("RGB")

        x = to_tensor(hazy).unsqueeze(0).to(device)
        y = to_tensor(clear).unsqueeze(0).to(device)
        H, W = x.shape[2:]
        out = model(pad_img(x, 4)).clamp(0, 1)[:, :, :H, :W]

        psnrs.append(float(calc_psnr(out, y)))
        ssims.append(float(calc_ssim(out, y)))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Hybrid GreenDEANet on Kaggle/Local")
    parser.add_argument("--data_dir", type=str, default="", help="Dataset root containing hazy/ and clear/")
    parser.add_argument("--ckpt", type=str, default="../trained_models/ITS/PSNR4131_SSIM9945.pth")
    parser.add_argument("--save_path", type=str, default="/kaggle/working/green_deanet_best.pth")
    parser.add_argument("--train_images", type=int, default=1000)
    parser.add_argument("--val_images", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze pretrained DEA-Net backbone")
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_pairs = discover_pairs(args.data_dir)
    random.shuffle(all_pairs)
    val_pairs = all_pairs[: args.val_images]
    train_pairs = all_pairs[args.val_images : args.val_images + args.train_images]
    print(f"Split -> train: {len(train_pairs)}, val (unseen): {len(val_pairs)}")

    model = GreenDEANet().to(device)
    model.load_pretrained_backbone(args.ckpt)
    print(f"Loaded pretrained backbone from: {args.ckpt}")

    base_psnr, base_ssim = evaluate(model, val_pairs, device)
    print(f"[Epoch 0 | Baseline] Val PSNR: {base_psnr:.2f} dB, Val SSIM: {base_ssim:.4f}")

    if args.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        green_params = [
            p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad
        ]
        backbone_params = list(model.backbone.parameters())
        params = [
            {"params": green_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr * 0.1},
        ]

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.L1Loss()

    train_loader = DataLoader(
        PairedDehazeDataset(train_pairs, crop_size=args.crop_size, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    best_psnr = base_psnr
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    torch.save(model.state_dict(), args.save_path)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        for hazy, clear in train_loader:
            hazy, clear = hazy.to(device), clear.to(device)
            optimizer.zero_grad()
            out = model(hazy)
            loss = criterion(out, clear)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        val_psnr, val_ssim = evaluate(model, val_pairs, device)
        elapsed = time.time() - t0
        print(
            f"[Epoch {epoch}/{args.epochs}] Loss: {running_loss / len(train_loader):.4f} | "
            f"Val PSNR: {val_psnr:.2f} dB | Val SSIM: {val_ssim:.4f} | Time: {elapsed:.1f}s"
        )
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(model.state_dict(), args.save_path)
            print(f"  -> Saved new best checkpoint ({best_psnr:.2f} dB) to {args.save_path}")


if __name__ == "__main__":
    main()
