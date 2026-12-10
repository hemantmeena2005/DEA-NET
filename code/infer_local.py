import argparse
import os
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

import torch.nn.functional as F

from model import Backbone


def pad_img(x, patch_size):
    _, _, h, w = x.size()
    mod_pad_h = (patch_size - h % patch_size) % patch_size
    mod_pad_w = (patch_size - w % patch_size) % patch_size
    return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), "reflect")


def main():
    parser = argparse.ArgumentParser(description="Local inference for DEA-Net (CPU/MPS/CUDA)")
    parser.add_argument("--input_dir", type=str, required=True, help="Folder containing hazy images")
    parser.add_argument("--output_dir", type=str, default="../results", help="Folder to save dehazed images")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="../trained_models/PSNR4131_SSIM9945.pth",
        help="Path to pretrained .pth checkpoint",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    network = Backbone().to(device)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    network.load_state_dict(ckpt)
    network.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = sorted(f for f in os.listdir(args.input_dir) if os.path.splitext(f)[1].lower() in exts)

    if not files:
        print(f"No images found in {args.input_dir}")
        return

    for f in files:
        img = Image.open(os.path.join(args.input_dir, f)).convert("RGB")
        x = to_tensor(img).unsqueeze(0).to(device)
        H, W = x.shape[2:]
        with torch.no_grad():
            x_pad = pad_img(x, 4)
            out = network(x_pad).clamp(0, 1)[:, :, :H, :W]
        save_image(out.cpu(), os.path.join(args.output_dir, f))
        print(f"Saved: {os.path.join(args.output_dir, f)}")


if __name__ == "__main__":
    main()
