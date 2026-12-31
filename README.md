# LinPart: Unsupervised Part Discovery with a Single Linear Head

LinPart discovers object parts without part annotations. It trains a single linear layer on the frozen patch tokens of DINOv2. The layer assigns each token to one of K parts, which are the same for all images, or to the background. The parts of a trained head can also be merged into fewer parts without further training.

![Overview of LinPart: an image, its frozen DINOv2 tokens, the shared linear head, the part assignment and the six losses](assets/overview.png)

## Setup

```sh
pip install -r requirements.txt
```

The code is tested with Python 3.10 and PyTorch 2.9, the version used for the paper, and 2.14. Training needs an NVIDIA GPU. The other scripts also run on the CPU, but scoring a whole benchmark takes hours there. On first use, timm downloads the DINOv2-B/14 weights (350 MB) from Hugging Face. Run the commands below from the root of the repository.

## Predict the parts of an image

```sh
python predict.py weights/cub_k16_seed1.pt bird.jpg parts.png
python predict.py weights/ood448_k50_seed1.pt image.jpg parts.png
```

`bird.jpg` and `image.jpg` stand for your own photos. `parts.png` is a palette image with the size of the photo. Every pixel holds the label of its part, 0 to K−1, or K for the background, which is shown in black. `numpy.asarray(PIL.Image.open("parts.png"))` reads the labels. The heads whose names begin with `cub` or `nabirds` are trained on birds, those with `ood` or `pascal` on many kinds of objects.

## Data

| Benchmark | Name | Folder given to `prepare.py` | Training / test images |
| --- | --- | --- | ---: |
| [CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | `cub` | the extracted archive | 5,994 / 5,794 |
| [NABirds](https://dl.allaboutbirds.org/nabirds) | `nabirds` | the extracted archive | 23,929 / 24,633 |
| [PartImageNet](https://github.com/TACJu/PartImageNet), OOD split | `ood` | the images in `train/`, and the two files created below | 14,864 / 1,659 |
| [PASCAL-Part](https://roozbehm.info/pascal-parts/pascal-parts.html) | `pascal` | `Annotations_Part/`, and the [VOC 2010](http://host.robots.ox.ac.uk/pascal/VOC/voc2010/) images in `VOCdevkit/VOC2010/` | 4,998 / 5,105 |

The split of PartImageNet-OOD comes from [PDiscoFormer](https://github.com/ananthu-aniraj/pdiscoformer). Run its script in a clone of that repository to create `train_train.json` and `train_test.json`:

```sh
python prepare_partimagenet_ood.py --anno_path /data/PartImageNet_OOD/train.json \
    --train_test_split_file data_sets/train_test_split_pimagenet_ood.txt --output_path /data/PartImageNet_OOD
```

Then list the images and convert the annotations:

```sh
python prepare.py cub /data/CUB_200_2011 datasets/cub --evaluation
python prepare.py nabirds /data/nabirds datasets/nabirds --evaluation
python prepare.py ood /data/PartImageNet_OOD datasets/ood --evaluation
python prepare.py pascal /data/pascal datasets/pascal --evaluation
```

Training reads only the lists of images; the annotations written with `--evaluation` serve the scores. On PASCAL-Part, heads are trained on the training split of VOC 2010 and tested on its validation split. On PartImageNet-OOD, `prepare.py` leaves out the 16 training images without part annotations, as the code of PDiscoFormer does, and one image that was missing from the copy of the benchmark used for the paper. The test images include one without part annotations, which counts as background everywhere.

## Train

```sh
python train.py cub datasets/cub runs/cub_k16 --evaluate
python train.py nabirds datasets/nabirds runs/nabirds_k11 --evaluate
python train.py ood datasets/ood runs/ood_k50 --evaluate
python train.py pascal datasets/pascal runs/pascal_k50 --evaluate
```

The last argument is the output folder. It receives the head (`head.pt`) and the settings, losses and scores (`summary.json`). On one NVIDIA RTX PRO 6000 Blackwell GPU, training and scoring take 6 minutes on CUB, 23 on NABirds, 8 on PartImageNet-OOD and 3 on PASCAL-Part, and PyTorch allocates less than 5 GiB of GPU memory.

All benchmarks share one recipe: the six losses have coefficient 1, and the head is trained for 10 epochs with AdamW, learning rate 0.1 and weight decay 0.2.

| Option | Meaning |
| --- | --- |
| `--parts K` | number of parts (default: 16 on CUB, 11 on NABirds, 50 on the others) |
| `--seed S` | random seed (default: 1); the paper reports seeds 1–3 |
| `--image-size 224` | smaller inputs on PartImageNet-OOD and PASCAL-Part (default: 448) |
| `--hidden UNITS` | MLP head with one hidden layer instead of the linear head; the paper trains these heads with smaller learning rates, on average 0.03, 0.02 and 0.015 for 256, 512 and 1024 units (`--set lr=0.03`) |
| `--evaluate` | score the final head on the test images |
| `--set NAME=VALUE ...` | change settings of `linpart/config.py`; `--set l_cons=0`, for example, removes the warp consistency loss |
| `--workers N` | processes that load images (default: 4); with 0, loading needs no shared memory, which Docker limits |

Two runs with the same seed give different heads, because some GPU operations are not repeatable and small differences grow during training. We repeated the four trainings above nine times in total. NMI and ARI differed from those of the heads in `weights/` by 0.1 to 3.1 points, most on CUB.

To train on other images, write `train_images.json` yourself: a JSON list of image paths relative to the folder of the file. Then run, for example, `python train.py ood my_images runs/my_images --parts 25`. The name `ood` stands for its settings: inputs of 448 pixels, and 50 parts without `--parts`. An epoch makes one update per 64 images, so consider more epochs for a small collection (`--set epochs=50`).

## Evaluate

```sh
python evaluate.py weights/cub_k16_seed1.pt datasets/cub --nme
python evaluate.py weights/nabirds_k11_seed1.pt datasets/nabirds --nme
python evaluate.py weights/ood448_k50_seed1.pt datasets/ood
python evaluate.py weights/pascal448_k50_seed1.pt datasets/pascal
```

`weights/` holds all 54 LinPart heads of the main table of the paper: 18 settings with three seeds each. A file name gives the benchmark, the input size in pixels (`ood` and `pascal` only), the number of parts K and the seed. The table shows the mean and standard deviation over the seeds. [weights/README.md](weights/README.md) lists the scores of every head.

| Heads | NME | NMI | ARI |
| --- | ---: | ---: | ---: |
| `cub_k4` | 8.18 ± 0.69 | 54.71 ± 6.47 | 22.13 ± 4.27 |
| `cub_k8` | 6.18 ± 0.23 | 71.70 ± 2.05 | 43.74 ± 2.39 |
| `cub_k16` | 5.53 ± 0.12 | 79.71 ± 1.37 | 69.68 ± 3.65 |
| `nabirds_k4` | 11.14 ± 0.77 | 54.10 ± 4.67 | 30.26 ± 2.84 |
| `nabirds_k8` | 8.65 ± 0.40 | 68.26 ± 2.76 | 50.58 ± 2.03 |
| `nabirds_k11` | 7.88 ± 0.09 | 77.48 ± 1.42 | 71.53 ± 4.77 |
| `ood224_k8` | – | 53.23 ± 2.45 | 74.56 ± 0.31 |
| `ood224_k25` | – | 59.46 ± 0.73 | 75.95 ± 0.17 |
| `ood224_k50` | – | 61.88 ± 0.09 | 76.39 ± 0.24 |
| `ood448_k8` | – | 52.79 ± 0.29 | 79.94 ± 0.01 |
| `ood448_k25` | – | 59.39 ± 0.99 | 81.00 ± 0.21 |
| `ood448_k50` | – | 62.68 ± 0.41 | 81.63 ± 0.09 |
| `pascal224_k8` | – | 41.37 ± 0.95 | 61.60 ± 1.16 |
| `pascal224_k25` | – | 48.64 ± 0.89 | 63.69 ± 1.07 |
| `pascal224_k50` | – | 49.13 ± 0.65 | 64.03 ± 0.62 |
| `pascal448_k8` | – | 40.33 ± 1.06 | 65.13 ± 1.05 |
| `pascal448_k25` | – | 47.87 ± 0.08 | 67.04 ± 0.30 |
| `pascal448_k50` | – | 50.59 ± 0.92 | 68.22 ± 0.90 |

- **NMI** and **ARI** compare predicted and annotated part labels: at the visible keypoints on CUB and NABirds, and at all pixels of a 224 × 224 grid on PartImageNet-OOD and PASCAL-Part. Object pixels without a part label, which PASCAL-Part has, count as background.
- **NME** (`--nme`, lower is better) is the error of keypoints predicted from the part centres by linear regression, in percent of the bounding box. The regression is fitted on the training images.
- Training crops the central square of an image. Evaluation and prediction resize the whole image to a square.
- On PartImageNet-OOD and PASCAL-Part, `evaluate.py` also prints NMI and ARI on the pixels with a part label alone (**FG**), the same with each of these pixels assigned to its most probable part (**Part**), and the IoU of all object pixels with all pixels assigned to a part (**FG IoU**).

## Merge parts

```sh
python coarsen.py weights/cub_k16_seed1.pt datasets/cub 8 > cub_k8.json
python evaluate.py weights/cub_k16_seed1.pt datasets/cub --mapping cub_k8.json
python predict.py weights/cub_k16_seed1.pt bird.jpg parts.png --mapping cub_k8.json
```

`coarsen.py` merges two parts at a time until the given number is left. It ranks the merges by four terms of the training objective and uses no annotations. The terms are computed on a sample of 1,536 training images, or 768 on the bird benchmarks; `--batches` changes the number. The output lists the new label of each part and, last, of the background. In this example, the eight merged parts reach 74.69 NMI and 53.02 ARI. `--criterion` selects one of the other merge scores that the paper compares.

## Code

| File | Contents |
| --- | --- |
| `linpart/config.py` | all settings; the defaults are the recipe of the paper |
| `linpart/losses/` | the six losses (Eqs. 2–8), one file each |
| `linpart/objective.py` | their weighted sum (Eq. 1) |
| `linpart/training.py` | the training loop |
| `linpart/evaluation.py` | NMI, ARI, foreground IoU and NME |
| `linpart/coarsening.py` | the merge score (Eqs. 9 and 10) and the merging |
| `linpart/backbone.py`, `linpart/head.py`, `linpart/data.py` | the DINOv2 tokens, the linear head, and the images and their augmentation |

## Citation

```bibtex
@inproceedings{jang2027linpart,
  title     = {{LinPart}: Unsupervised Part Discovery with a Single Linear Head},
  author    = {Jang, Seungwoo and Kim, Kwangsu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License and acknowledgements

This repository is released under the [MIT license](LICENSE). The backbone is [DINOv2](https://github.com/facebookresearch/dinov2) with registers, loaded through [timm](https://github.com/huggingface/pytorch-image-models). The PartImageNet-OOD split and the regression behind NME follow [PDiscoFormer](https://github.com/ananthu-aniraj/pdiscoformer). The benchmarks have their own terms of use.
