"""Merge the parts of a head into fewer parts without training or annotations.

Prints the new label of each part and, last, of the background as a JSON list.
"""
import argparse
import json
from pathlib import Path

import torch

from linpart.backbone import load_backbone
from linpart.coarsening import CRITERIA, collect, merge
from linpart.head import load_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path, help="head.pt written by train.py, or a file of weights/")
    parser.add_argument("metadata", type=Path, help="folder written by prepare.py")
    parser.add_argument("parts", type=int, help="number of parts after merging")
    parser.add_argument("--criterion", choices=CRITERIA, default="final",
                        help="final: merge score of LinPart (default); the others are compared with it in the paper, "
                             "see linpart/coarsening.py")
    parser.add_argument("--batches", type=int, default=24, help="batches of training images (default: 24)")
    parser.add_argument("--batch-size", type=int, help="default: 32 on the bird benchmarks, 64 on the others")
    parser.add_argument("--workers", type=int, default=4, help="processes that load images (default: 4)")
    options = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head, config = load_head(options.head, device)
    if not 1 <= options.parts < config.parts:
        parser.error(f"the head has {config.parts} parts, so the new number must be between 1 and {config.parts - 1}")

    backbone = load_backbone(config.image_size, device)
    statistics = collect(backbone, head, config, options.metadata, options.batches, options.batch_size,
                         options.workers)
    print(json.dumps(merge(statistics, config, options.parts, options.criterion)))


if __name__ == "__main__":
    main()
