"""Predict the parts of one image."""
import argparse
import colorsys
from pathlib import Path

import torch
from PIL import Image, ImageOps

from linpart.backbone import load_backbone, patch_tokens
from linpart.coarsening import load_mapping
from linpart.data import evaluation_transform
from linpart.head import load_head, upsample


def palette(parts):
    """Colours of the parts, with black for the background."""
    colours = [colorsys.hsv_to_rgb(part * 0.61803398875 % 1, 0.75, 0.95) for part in range(parts)]
    return [round(255 * channel) for colour in colours for channel in colour] + [0, 0, 0] * (256 - parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path, help="head.pt written by train.py, or a file of weights/")
    parser.add_argument("image", type=Path, help="photo in any format that Pillow reads")
    parser.add_argument("output", type=Path, help="PNG with the label of each pixel, at the size of the image")
    parser.add_argument("--mapping", type=Path, help="file with the merged labels, written by coarsen.py")
    options = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head, config = load_head(options.head, device)
    if config.parts > 255:
        parser.error("a palette image holds at most 256 labels")
    mapping = load_mapping(options.mapping, config.parts) if options.mapping else None
    with Image.open(options.image) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")  # upright, as image viewers show the photo
    pixels = evaluation_transform(config.image_size)(image).unsqueeze(0).to(device)
    backbone = load_backbone(config.image_size, device)
    with torch.inference_mode():
        logits = head(patch_tokens(backbone, pixels))
        labels, parts = upsample(logits, config.image_size).argmax(1)[0], config.parts
        if mapping:
            labels, parts = torch.tensor(mapping, device=device)[labels], mapping[-1]
    mask = Image.fromarray(labels.byte().cpu().numpy())
    mask.putpalette(palette(parts))
    mask.resize(image.size, Image.Resampling.NEAREST).save(options.output, format="PNG")


if __name__ == "__main__":
    main()
