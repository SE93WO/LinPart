"""Train a LinPart head."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from linpart.config import BIRDS, PARTS, Config
from linpart.evaluation import evaluate, new_scores
from linpart.head import save_head
from linpart.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=PARTS, help="ood is PartImageNet-OOD, pascal is PASCAL-Part")
    parser.add_argument("metadata", type=Path, help="folder written by prepare.py")
    parser.add_argument("output", type=Path, help="folder for head.pt and summary.json")
    defaults = ", ".join(f"{parts} for {name}" for name, parts in PARTS.items())
    parser.add_argument("--parts", type=int, help=f"number of parts K (default: {defaults})")
    parser.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    parser.add_argument("--image-size", type=int, choices=[224, 448], help="for ood and pascal (default: 448)")
    parser.add_argument("--hidden", type=int, default=0, metavar="UNITS",
                        help="use an MLP head with one hidden layer of this size; it needs a smaller learning rate, "
                             "see README.md")
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                        help="change settings of linpart/config.py, for example --set l_cons=0 'aug_scale=(0.5, 1.5)'")
    parser.add_argument("--evaluate", action="store_true", help="score the final head on the test images")
    parser.add_argument("--workers", type=int, default=4, help="processes that load images (default: 4)")
    options = parser.parse_args()
    if options.image_size and options.dataset in BIRDS:
        parser.error("--image-size applies to ood and pascal; the bird benchmarks use 518")
    if options.parts is not None and options.parts < 1:
        parser.error("--parts must be positive")
    if (options.output / "head.pt").exists():
        parser.error(f"{options.output} already contains a head")

    config = Config(options.dataset, options.parts, options.image_size, options.seed, options.hidden)
    try:
        config.change(options.set)
    except ValueError as error:
        parser.error(f"--set: {error}")
    if options.evaluate:
        new_scores(options.metadata, config, "cpu")  # without annotations, stop now and not after training
    if not torch.cuda.is_available():
        parser.error("training needs an NVIDIA GPU")

    options.output.mkdir(parents=True, exist_ok=True)
    backbone, head, history = train(config, options.metadata, options.workers)
    save_head(head, config, options.output / "head.pt")
    summary, summary_file = {"config": asdict(config), "epochs": history}, options.output / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2))
    if options.evaluate:
        summary["scores"] = evaluate(backbone, head, config, options.metadata, options.workers)
        print("  ".join(f"{name} {value:.2f}" for name, value in summary["scores"].items()))
        summary_file.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
