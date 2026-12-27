"""Score a head on the test images."""
import argparse
from pathlib import Path

import torch

from linpart.backbone import load_backbone
from linpart.coarsening import load_mapping
from linpart.config import BIRDS
from linpart.evaluation import evaluate, landmark_error
from linpart.head import load_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path, help="head.pt written by train.py, or a file of weights/")
    parser.add_argument("metadata", type=Path, help="folder written by prepare.py --evaluation")
    parser.add_argument("--mapping", type=Path, help="file with the merged labels, written by coarsen.py")
    parser.add_argument("--nme", action="store_true",
                        help="also compute the landmark error on the bird benchmarks, which reads all training images")
    parser.add_argument("--workers", type=int, default=4, help="processes that load images (default: 4)")
    options = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    head, config = load_head(options.head, device)
    if options.nme and config.dataset not in BIRDS:
        parser.error("--nme needs keypoints, which only the bird benchmarks have")
    if options.nme and options.mapping:
        parser.error("--nme scores the parts of the head itself and cannot be combined with --mapping")
    mapping = load_mapping(options.mapping, config.parts) if options.mapping else None

    backbone = load_backbone(config.image_size, device)
    scores = evaluate(backbone, head, config, options.metadata, options.workers, mapping)
    if options.nme:
        scores["NME"] = landmark_error(backbone, head, config, options.metadata, options.workers)
    print("  ".join(f"{name} {value:.2f}" for name, value in scores.items()))


if __name__ == "__main__":
    main()
