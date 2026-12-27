"""Settings of LinPart. The defaults are the recipe of the paper, which all benchmarks share."""
import ast
from dataclasses import dataclass, fields

PARTS = {"cub": 16, "nabirds": 11, "ood": 50, "pascal": 50}  # default number of parts K
BIRDS = ("cub", "nabirds")  # benchmarks annotated with keypoints; the others have part masks


@dataclass
class Config:
    dataset: str                    # cub, nabirds, ood (PartImageNet-OOD) or pascal (PASCAL-Part)
    parts: int = None               # number of part slots K, see PARTS for the defaults
    image_size: int = None          # side of the input: 518 on the bird benchmarks, 448 on the others
    seed: int = 1
    hidden: int = 0                 # hidden units of an MLP head; 0 is the linear head

    # Coefficients of the six losses (Eq. 1)
    l_rec: float = 1.0              # feature reconstruction
    l_fg: float = 1.0               # foreground anchor
    l_corr: float = 1.0             # correspondence
    l_tv: float = 1.0               # spatial smoothness
    l_use: float = 1.0              # slot usage
    l_cons: float = 1.0             # warp consistency

    # Foreground anchor (Eqs. 3 and 4)
    fg_neighbours: int = 20         # similar tokens of other images whose scores are mixed in, k_fg
    fg_mix: float = 0.5             # weight of their mean score, alpha; both also apply to the outline in Eq. 6
    fg_split: float = 0.7           # mixed score that separates foreground from background, c
    fg_margin: float = 0.6          # hinge margin, tau

    # Correspondence (Eq. 5)
    corr_samples: int = 32          # a batch of B images gives up to 32 B sampled tokens
    corr_foreground: float = 0.5    # foreground probability above which a token can be sampled
    corr_neighbours: int = 5        # positive partners per token, k_corr
    corr_negatives: int = 20        # random partners per token
    corr_kind: float = 0.2          # similarity above which two images show the same kind of object, theta

    # Slot usage (Eq. 7)
    use_foreground: float = 0.3     # foreground probability above which a token takes part
    use_temperature: float = 0.07   # sharpening of the target
    use_iterations: int = 3         # Sinkhorn normalization steps

    # Warp consistency (Eq. 8). Translations are in units of half the image side: 0.4 is 20% of the side.
    warp_degrees: float = 90.0
    warp_translation: float = 0.4
    warp_scale: tuple = (0.8, 1.2)  # of the sampling grid: above 1, the content shrinks

    # Augmentation of the training images
    aug_degrees: float = 45.0
    aug_translation: float = 0.4
    aug_scale: tuple = (0.8, 1.2)   # of the content: above 1, it grows
    aug_flip: float = 0.5           # probability of a horizontal flip

    # Optimization: AdamW, cosine decay to zero with one step per epoch
    epochs: int = 10
    batch_size: int = 64
    lr: float = 0.1
    weight_decay: float = 0.2
    clip: float = 5.0               # largest gradient norm

    def __post_init__(self):
        if self.parts is None:
            self.parts = PARTS[self.dataset]
        if self.image_size is None:
            self.image_size = 518 if self.dataset in BIRDS else 448

    def change(self, assignments):
        """Change settings given as text, for example ["l_cons=0", "aug_scale=(0.5, 1.5)"]."""
        names = {field.name for field in fields(self)} - {"dataset", "parts", "image_size", "seed", "hidden"}
        for assignment in assignments:
            name, _, value = assignment.partition("=")
            if name not in names:
                raise ValueError(f"{name!r} is not a setting that can be changed here, see linpart/config.py")
            try:
                setattr(self, name, ast.literal_eval(value))
            except (ValueError, SyntaxError):
                raise ValueError(f"{assignment!r} needs a Python value such as 0.5 or (0.8, 1.2)") from None
