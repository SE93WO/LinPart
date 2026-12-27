"""List the images of a benchmark and, with --evaluation, convert its annotations.

The output folder receives train_images.json and test_images.json, with paths relative to that folder.
--evaluation adds, on CUB and NABirds, the keypoints, their visibility and the bounding boxes of both splits in
units of the image size ({split}_keypoints.npy, {split}_visible.npy, {split}_boxes.npy), and on PartImageNet-OOD
and PASCAL-Part the part labels of the test images on a grid of 224 x 224 pixels (test_labels.npy: 0 is background
and 255 an object pixel without a part label).
"""
import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABEL_SIZE = 224
# This training image of PartImageNet-OOD was missing from the copy of the benchmark used for the paper.
LEFT_OUT = "n02109961_3902.JPEG"


def write_images(output, split, paths):
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    (output / f"{split}_images.json").write_text(json.dumps([os.path.relpath(path, output) for path in paths]))
    print(f"{split}: {len(paths):,} images")


def read_table(path):
    """Rows of a text file of CUB or NABirds: the image identifier and the other columns."""
    return [line.split() for line in path.read_text().splitlines()]


def prepare_birds(root, output, evaluation):
    """CUB-200-2011 and NABirds, which share their file format."""
    images = dict(line.strip().split(maxsplit=1) for line in (root / "images.txt").read_text().splitlines())
    in_training = {image: flag == "1" for image, flag in read_table(root / "train_test_split.txt")}
    for split in ("train", "test"):
        names = [image for image in images if in_training[image] == (split == "train")]
        paths = [root / "images" / images[image] for image in names]
        write_images(output, split, paths)
        if not evaluation:
            continue
        sizes = np.empty((len(paths), 2))
        for row, path in enumerate(paths):
            with Image.open(path) as image:
                sizes[row] = image.size
        column = {part: i for i, part in enumerate(sorted(int(row[0]) for row in read_table(root / "parts/parts.txt")))}
        row_of = {image: row for row, image in enumerate(names)}
        keypoints = np.zeros((len(names), len(column), 2), np.float32)
        visible = np.zeros(keypoints.shape[:2], bool)
        for image, part, x, y, flag in read_table(root / "parts/part_locs.txt"):
            if image in row_of:
                keypoints[row_of[image], column[int(part)]] = float(x), float(y)
                visible[row_of[image], column[int(part)]] = flag == "1"
        boxes = {image: [float(value) for value in box] for image, *box in read_table(root / "bounding_boxes.txt")}
        keypoints /= sizes[:, None]
        np.save(output / f"{split}_keypoints.npy", keypoints)
        np.save(output / f"{split}_visible.npy", visible)
        np.save(output / f"{split}_boxes.npy", np.array([boxes[image] for image in names]) / np.tile(sizes, 2))


def prepare_part_imagenet(root, output, evaluation):
    """PartImageNet-OOD, with the split files of PDiscoFormer. As in its code, training images without annotations
    are left out. The test images include one without annotations, which counts as background everywhere."""
    for split in ("train", "test"):
        content = json.loads((root / f"train_{split}.json").read_text())
        annotations = defaultdict(list)
        for annotation in content["annotations"]:
            annotations[annotation["image_id"]].append(annotation)
        images = content["images"]
        if split == "train":
            images = [image for image in images
                      if image["id"] in annotations and Path(image["file_name"]).name != LEFT_OUT]
        write_images(output, split, [root / "train" / image["file_name"] for image in images])
        if evaluation and split == "test":
            labels = np.zeros((len(images), LABEL_SIZE, LABEL_SIZE), np.uint8)
            for row, image in enumerate(images):
                canvas = Image.new("L", (LABEL_SIZE, LABEL_SIZE))
                x_scale, y_scale = LABEL_SIZE / image["width"], LABEL_SIZE / image["height"]
                for annotation in annotations[image["id"]]:
                    for polygon in annotation["segmentation"]:
                        if len(polygon) >= 6:
                            corners = [(x * x_scale, y * y_scale) for x, y in zip(polygon[::2], polygon[1::2])]
                            ImageDraw.Draw(canvas).polygon(corners, fill=annotation["category_id"] + 1)
                labels[row] = canvas
            np.save(output / "test_labels.npy", labels)


def prepare_pascal_part(root, output, evaluation):
    """PASCAL-Part: the training and validation images of VOC2010."""
    voc = root / "VOCdevkit" / "VOC2010"
    for split, name in (("train", "train"), ("test", "val")):
        names = (voc / "ImageSets" / "Main" / f"{name}.txt").read_text().split()
        paths = [voc / "JPEGImages" / f"{image}.jpg" for image in names]
        write_images(output, split, paths)
        if evaluation and split == "test":
            labels, known = np.zeros((len(names), LABEL_SIZE, LABEL_SIZE), np.uint8), {}
            for row, path in enumerate(paths):
                labels[row] = pascal_labels(path, root / "Annotations_Part" / f"{path.stem}.mat", known)
            np.save(output / "test_labels.npy", labels)


def pascal_labels(image, annotation, known):
    """Part labels of an image. known maps the names of the parts found so far to labels and is extended here.

    Numbered copies of a part (wheel_1, wheel_2) share a label. Later objects overwrite earlier ones.
    """
    from scipy.io import loadmat

    def as_list(x):
        return [x] if isinstance(x, dict) else list(x)

    with Image.open(image) as picture:
        width, height = picture.size
    canvas = np.zeros((height, width), np.uint8)
    for item in as_list(loadmat(annotation, simplify_cells=True)["anno"]["objects"]):
        canvas[np.asarray(item["mask"], bool)] = 255
        for part in as_list(item["parts"]):
            name = item["class"], re.sub(r"_\d+$", "", str(part["part_name"]))
            canvas[np.asarray(part["mask"], bool)] = known.setdefault(name, len(known) + 1)
    return Image.fromarray(canvas).resize((LABEL_SIZE, LABEL_SIZE), Image.Resampling.NEAREST)


PREPARE = {"cub": prepare_birds, "nabirds": prepare_birds, "ood": prepare_part_imagenet, "pascal": prepare_pascal_part}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=PREPARE)
    parser.add_argument("root", type=Path, help="folder with the extracted benchmark")
    parser.add_argument("output", type=Path, help="folder for the lists and annotations")
    parser.add_argument("--evaluation", action="store_true", help="also convert the annotations")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    PREPARE[options.dataset](options.root.resolve(), options.output.resolve(), options.evaluation)
