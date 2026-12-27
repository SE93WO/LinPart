"""Agreement of the predicted parts with annotated keypoints or part masks."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from linpart.backbone import patch_tokens
from linpart.config import BIRDS
from linpart.data import Images, evaluation_transform, make_loader
from linpart.head import upsample

UNLABELLED = 255  # object pixel without a part label


def nmi_ari(table):
    """NMI and ARI in percent from the counts [annotated labels, predicted labels].

    NMI is normalized by the arithmetic mean of the two entropies.
    """
    table = np.asarray(table, dtype=np.float64)
    n, rows, columns = table.sum(), table.sum(1), table.sum(0)

    def entropy(counts):
        p = counts[counts > 0] / n
        return -(p * np.log(p)).sum()

    def pairs(counts):
        return (counts * (counts - 1) / 2).sum()

    row, column = table.nonzero()
    cells = table[row, column]
    information = (cells / n * np.log(cells / rows[row] / columns[column] * n)).sum()
    nmi = information / ((entropy(rows) + entropy(columns)) / 2)
    expected = pairs(rows) * pairs(columns) / pairs(n)
    ari = (pairs(cells) - expected) / ((pairs(rows) + pairs(columns)) / 2 - expected)
    return 100 * nmi, 100 * ari


def merge_labels(table, mapping):
    """Counts after the predicted labels are replaced by mapping[label]."""
    merged = np.zeros((len(table), max(mapping) + 1), dtype=table.dtype)
    np.add.at(merged.T, np.asarray(mapping), table.T)
    return merged


class KeypointScores:
    """NMI and ARI of the labels predicted at the visible keypoints of the test images."""

    def __init__(self, metadata, config, device):
        self.keypoints = torch.from_numpy(load_annotation(metadata, "test_keypoints.npy")).to(device)
        self.visible = torch.from_numpy(load_annotation(metadata, "test_visible.npy")).to(device)
        self.size, self.seen = config.image_size, 0
        self.table = torch.zeros(self.keypoints.shape[1], config.parts + 1, dtype=torch.int64, device=device)

    def add(self, logits):
        """Logits [B, N, K+1] of the next images."""
        rows = slice(self.seen, self.seen + len(logits))
        self.seen += len(logits)
        maps = upsample(logits, self.size)
        points = (self.keypoints[rows] * 2 - 1).unsqueeze(2)
        labels = F.grid_sample(maps, points, mode="nearest", align_corners=False).argmax(1).squeeze(-1)
        visible = self.visible[rows]
        keypoint = torch.arange(len(self.table), device=labels.device).expand_as(labels)
        self.table += count(keypoint[visible], labels[visible], self.table.shape)

    def result(self, mapping):
        table = self.table.cpu().numpy()
        nmi, ari = nmi_ari(table if mapping is None else merge_labels(table, mapping))
        return {"NMI": nmi, "ARI": ari}


class PixelScores:
    """Scores of the pixel labels of the test images, on a grid of 224 x 224 pixels.

    NMI and ARI cover all pixels, and object pixels without a part label count as background. FG NMI and FG ARI
    cover the pixels with a part label. Part NMI and Part ARI cover the same pixels, each assigned to its most
    probable part even where the background is more probable. FG IoU compares all object pixels with all pixels
    assigned to a part.
    """

    def __init__(self, metadata, config, device):
        self.labels = torch.from_numpy(load_annotation(metadata, "test_labels.npy")).to(device)
        self.size, self.seen = config.image_size, 0
        annotated = int(self.labels.masked_fill(self.labels == UNLABELLED, 0).max()) + 1
        self.table = torch.zeros(annotated, config.parts + 1, dtype=torch.int64, device=device)
        self.part_table = torch.zeros(annotated, config.parts, dtype=torch.int64, device=device)
        self.overlap = self.union = 0

    def add(self, logits):
        """Logits [B, N, K+1] of the next images."""
        labels = self.labels[self.seen:self.seen + len(logits)].long()
        self.seen += len(logits)
        step = self.size // labels.shape[-1]
        maps = upsample(logits, self.size)
        predicted = maps.argmax(1)[:, ::step, ::step]
        part = maps[:, :-1].argmax(1)[:, ::step, ::step]
        is_object, in_part = labels > 0, predicted < logits.shape[-1] - 1
        self.overlap += (is_object & in_part).sum().item()
        self.union += (is_object | in_part).sum().item()
        labels = labels.masked_fill(labels == UNLABELLED, 0)
        self.table += count(labels, predicted, self.table.shape)
        self.part_table += count(labels[labels > 0], part[labels > 0], self.part_table.shape)

    def result(self, mapping):
        table, part_table = self.table.cpu().numpy(), self.part_table.cpu().numpy()
        if mapping is not None:
            table, part_table = merge_labels(table, mapping), merge_labels(part_table, mapping[:-1])
        scores = {}
        for name, counts in (("", table), ("FG ", table[1:]), ("Part ", part_table[1:])):
            scores[name + "NMI"], scores[name + "ARI"] = nmi_ari(counts)
        return {**scores, "FG IoU": 100 * self.overlap / self.union}


def count(annotated, predicted, shape):
    """Table of how often each annotated label meets each predicted label."""
    return torch.bincount((annotated * shape[1] + predicted).flatten(), minlength=shape[0] * shape[1]).view(shape)


def load_annotation(metadata, name):
    path = Path(metadata) / name
    if not path.exists():
        raise SystemExit(f"{path} does not exist. Run prepare.py with --evaluation to convert the annotations.")
    return np.load(path)


def new_scores(metadata, config, device):
    """Empty KeypointScores or PixelScores, depending on the annotations of the benchmark."""
    return (KeypointScores if config.dataset in BIRDS else PixelScores)(metadata, config, device)


@torch.inference_mode()
def evaluate(backbone, head, config, metadata, workers, mapping=None):
    """Scores of a head on the test images in percent. mapping merges the parts, see coarsen.py."""
    device = next(head.parameters()).device
    scores = new_scores(metadata, config, device)
    images = Images(metadata, "test", evaluation_transform(config.image_size))
    for batch in make_loader(images, 64, workers):
        logits = head(patch_tokens(backbone, batch.to(device, non_blocking=True)))
        for block in logits.split(8):  # in blocks, because the maps at the image size need much memory
            scores.add(block)
    return scores.result(mapping)


@torch.inference_mode()
def part_centres(backbone, head, config, metadata, split, workers):
    """Centres of the part maps [images, K, 2] in units of the image size, and which parts are present.

    A part is present if its probability exceeds 0.5 somewhere.
    """
    device = next(head.parameters()).device
    images = Images(metadata, split, evaluation_transform(config.image_size))
    centres, present = [], []
    for batch in make_loader(images, 64, workers):
        # In bfloat16, as for the paper. Full precision changes the NME by less than 0.01.
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            tokens = patch_tokens(backbone, batch.to(device, non_blocking=True))
        parts, _ = head.assign(tokens.float())
        side = int(parts.shape[2] ** 0.5)
        maps, position = parts.unflatten(2, (side, side)), torch.arange(side, device=device).float()
        total = maps.sum((2, 3)).clamp(min=1e-8)
        x, y = (maps * position).sum((2, 3)) / total, (maps * position[:, None]).sum((2, 3)) / total
        centres.append(((torch.stack([x, y], -1) + 0.5) / side).cpu())
        present.append((maps.amax((2, 3)) > 0.5).cpu())
    return torch.cat(centres).numpy(), torch.cat(present).numpy()


def landmark_error(backbone, head, config, metadata, workers):
    """NME: mean error of keypoints predicted from the part centres, in percent of the bounding box.

    As in the evaluation code of PDiscoFormer, a linear regression per keypoint is fitted on the training images
    and applied to the test images. Centres and keypoints are standardized, and absent parts enter as zero.
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    splits = []
    for split in ("train", "test"):
        keypoints, visible, boxes = (load_annotation(metadata, f"{split}_{name}.npy")
                                     for name in ("keypoints", "visible", "boxes"))
        centres, present = part_centres(backbone, head, config, metadata, split, workers)
        corner, extent = boxes[:, None, :2], boxes[:, None, 2:]
        centres = ((centres - corner) / extent).reshape(len(centres), -1)
        splits.append((centres, present.repeat(2, axis=1), (keypoints - corner) / extent, visible))

    errors = []
    for keypoint in range(keypoints.shape[1]):
        selected = []  # the images of both splits in which the keypoint is visible
        for centres, present, target, visible in splits:
            rows = visible[:, keypoint]
            selected += centres[rows], present[rows], target[rows, keypoint]
        train_centres, train_present, train_target, test_centres, test_present, test_target = selected
        x, y = StandardScaler().fit(train_centres), StandardScaler().fit(train_target)
        regression = LinearRegression(fit_intercept=False)
        regression.fit(np.where(train_present, x.transform(train_centres), 0), y.transform(train_target))
        predicted = regression.predict(np.where(test_present, x.transform(test_centres), 0))
        errors.append(np.linalg.norm(y.inverse_transform(predicted) - test_target, axis=1))
    return 100 * np.concatenate(errors).mean()
