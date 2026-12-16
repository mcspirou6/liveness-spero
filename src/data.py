"""Datasets, discovery and corruption utilities.

Label convention: 0 = real (bona fide), 1 = spoof (presentation attack).
"""

from __future__ import annotations

import os
import random
import re
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Corruption conditions used for the robustness experiment (E3).
CORRUPTIONS = [
    "clean",
    "jpeg_q90",
    "jpeg_q70",
    "jpeg_q50",
    "jpeg_q30",
    "down2",
    "down4",
    "whatsapp",
    "blur",
]


def build_transform(img_size: int = 128, train: bool = False) -> transforms.Compose:
    if train:
        ops = [
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        ]
    else:
        ops = [transforms.Resize((img_size, img_size))]
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    if train:
        ops.append(transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3)))
    return transforms.Compose(ops)


# ---------------------------------------------------------------------------
# LCC-FASD (primary dataset)
# ---------------------------------------------------------------------------

def find_lcc_root(base: str | os.PathLike, max_depth: int = 6) -> Path | None:
    """Recursively look for the folder that contains LCC_FASD_training / _evaluation."""
    base = Path(base)
    if not base.exists():
        return None
    base_parts = len(base.resolve().parts)
    for dirpath, dirnames, _ in os.walk(base):
        depth = len(Path(dirpath).resolve().parts) - base_parts
        if depth > max_depth:
            dirnames[:] = []
            continue
        names = {d for d in dirnames if d.startswith("LCC_FASD_")}
        if names & {"LCC_FASD_training", "LCC_FASD_development", "LCC_FASD_evaluation"}:
            return Path(dirpath)
    return None


def _iter_files(folder: Path, exts=IMAGE_EXTS):
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _label_from_filename(name: str) -> int | None:
    n = name.lower()
    if n.startswith("real"):
        return 0
    if n.startswith("spoof"):
        return 1
    tokens = [t for t in re.split(r"[^a-z]+", n) if t]
    if "real" in tokens or "live" in tokens or "genuine" in tokens:
        return 0
    if "spoof" in tokens or "fake" in tokens or "attack" in tokens:
        return 1
    return None


def list_lcc_files(lcc_root: str | os.PathLike, split: str) -> list[tuple[Path, int]]:
    """Return [(path, label)] for the official LCC-FASD train/dev/test splits."""
    root = Path(lcc_root)
    split = split.lower()
    items: list[tuple[Path, int]] = []

    if split in ("train", "training"):
        folder = root / "LCC_FASD_training"
        if not folder.exists():
            raise FileNotFoundError(f"Missing {folder}")
        items = [(p, 0) for p in _iter_files(folder / "real")] + [(p, 1) for p in _iter_files(folder / "spoof")]
        return items

    if split in ("dev", "val", "valid", "validation", "development"):
        folder = root / "LCC_FASD_development"
        if not folder.exists():
            raise FileNotFoundError(f"Missing {folder}")
        items = [(p, 0) for p in _iter_files(folder / "real")] + [(p, 1) for p in _iter_files(folder / "spoof")]
        return items

    if split in ("test", "testing", "eval", "evaluation"):
        folder = None
        for name in ("LCC_FASD_evaluation", "LCC_FASD_test", "LCC_FASD_testing"):
            if (root / name).exists():
                folder = root / name
                break
        if folder is None:
            raise FileNotFoundError(f"No LCC_FASD_evaluation folder under {root}")
        if (folder / "real").exists() and (folder / "spoof").exists():
            return [(p, 0) for p in _iter_files(folder / "real")] + [(p, 1) for p in _iter_files(folder / "spoof")]
        for p in _iter_files(folder):
            label = _label_from_filename(p.name)
            if label is not None:
                items.append((p, label))
        if not items:
            raise RuntimeError(f"No labelled files found in {folder}")
        return items

    raise ValueError(f"Unknown split: {split}")


class LCCFASDDataset(Dataset):
    """Returns (PIL image, label, path). Apply transform=None to get raw PIL images."""

    def __init__(self, root, split="train", transform=None, max_per_class: int | None = None, seed: int = 42):
        self.root = Path(root)
        self.split = split
        self.transform = transform
        items = list_lcc_files(self.root, split)
        if max_per_class:
            rng = random.Random(seed)
            real = [x for x in items if x[1] == 0]
            spoof = [x for x in items if x[1] == 1]
            real = rng.sample(real, min(len(real), max_per_class))
            spoof = rng.sample(spoof, min(len(spoof), max_per_class))
            items = real + spoof
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label, str(path)

    def class_counts(self) -> dict:
        return {
            "real": sum(1 for _, y in self.items if y == 0),
            "spoof": sum(1 for _, y in self.items if y == 1),
        }


# ---------------------------------------------------------------------------
# Corruption (E3)
# ---------------------------------------------------------------------------

def apply_corruption(img: Image.Image, name: str | None) -> Image.Image:
    """Apply a deterministic corruption at native resolution (PIL level)."""
    if not name or name in ("clean", "none"):
        return img
    img = img.convert("RGB")
    w, h = img.size

    if name.startswith("jpeg_q"):
        q = int(name.split("q")[1])
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    if name == "down2":
        small = img.resize((max(1, w // 2), max(1, h // 2)), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)

    if name == "down4":
        small = img.resize((max(1, w // 4), max(1, h // 4)), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)

    if name == "whatsapp":
        small = img.resize((max(1, w // 2), max(1, h // 2)), Image.BICUBIC)
        buf = BytesIO()
        small.save(buf, format="JPEG", quality=60)
        buf.seek(0)
        small = Image.open(buf).convert("RGB")
        return small.resize((w, h), Image.BICUBIC)

    if name == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5))

    if name == "dark":
        return ImageEnhance.Brightness(img).enhance(0.6)

    raise ValueError(f"Unknown corruption: {name}")


class CorruptedDataset(Dataset):
    """Wrap a dataset returning (PIL, label, path); corrupt the PIL image then apply transform."""

    def __init__(self, base, corruption: str, transform=None):
        self.base = base
        self.corruption = corruption
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label, path = self.base[idx]
        img = apply_corruption(img, self.corruption)
        if self.transform is not None:
            img = self.transform(img)
        return img, label, path


# ---------------------------------------------------------------------------
# Generic dataset discovery (cross-dataset evaluation E2)
# ---------------------------------------------------------------------------

REAL_TOKENS = {"real", "live", "genuine", "bonafide"}
SPOOF_TOKENS = {
    "spoof", "fake", "attack", "print", "printout", "printouts",
    "replay", "screen", "mask", "cutout", "cutouts",
}


def _classify_dirname(name: str) -> int | None:
    tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
    has_real = any(t in REAL_TOKENS for t in tokens)
    has_spoof = any(t in SPOOF_TOKENS for t in tokens)
    if has_real and not has_spoof:
        return 0
    if has_spoof and not has_real:
        return 1
    return None


def _split_of(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    if parts & {"test", "testing", "eval", "evaluation"}:
        return "test"
    if parts & {"val", "valid", "validation", "dev", "development"}:
        return "val"
    if parts & {"train", "training"}:
        return "train"
    return "all"


def discover_generic(
    root: str | os.PathLike,
    split: str = "auto",
    max_per_class: int | None = None,
    seed: int = 42,
) -> list[tuple[Path, int, float | None]]:
    """Find (path, label, frame_fraction) items in an arbitrary folder tree.

    Class directories are recognised by name (real/live/genuine vs spoof/fake/attack/print/replay/...).
    Images are used directly; videos contribute one mid-frame (frame_fraction=0.5).
    """
    root = Path(root)
    if not root.exists():
        return []

    selected_dirs: list[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        dp = Path(dirpath)
        if dp.resolve() == root.resolve():
            continue  # never classify the root itself
        label = _classify_dirname(dp.name)
        if label is None:
            continue
        if any(_is_within(dp, parent) for parent in selected_dirs):
            continue
        selected_dirs.append(dp)

    items: list[tuple[Path, int, float | None]] = []
    for d in selected_dirs:
        label = _classify_dirname(d.name)
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            suffix = p.suffix.lower()
            if suffix in IMAGE_EXTS:
                items.append((p, label, None))
            elif suffix in VIDEO_EXTS:
                items.append((p, label, 0.5))

    if not items:
        return []

    if split == "auto":
        test_items = [it for it in items if _split_of(it[0]) == "test"]
        if sum(1 for _, y, _ in test_items if y == 0) >= 5 and sum(1 for _, y, _ in test_items if y == 1) >= 5:
            items = test_items
    elif split in ("test", "testing", "eval", "evaluation"):
        items = [it for it in items if _split_of(it[0]) == "test"]
    elif split in ("val", "dev", "valid", "validation"):
        items = [it for it in items if _split_of(it[0]) == "val"]
    elif split in ("train", "training"):
        items = [it for it in items if _split_of(it[0]) == "train"]

    if max_per_class:
        rng = random.Random(seed)
        real = [x for x in items if x[1] == 0]
        spoof = [x for x in items if x[1] == 1]
        real = rng.sample(real, min(len(real), max_per_class))
        spoof = rng.sample(spoof, min(len(spoof), max_per_class))
        items = real + spoof

    return items


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _load_frame(path: Path, frame_frac: float | None) -> Image.Image:
    if path.suffix.lower() in VIDEO_EXTS:
        import cv2

        cap = cv2.VideoCapture(str(path))
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frac = 0.5 if frame_frac is None else float(frame_frac)
            idx = int(max(0, min(count - 1, round(count * frac)))) if count > 0 else 0
            if idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            return Image.new("RGB", (128, 128), color=(127, 127, 127))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame)
    with Image.open(path) as im:
        return im.convert("RGB")


class GenericFaceDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label, frame_frac = self.items[idx]
        img = _load_frame(Path(path), frame_frac)
        if self.transform is not None:
            img = self.transform(img)
        return img, label, str(path)

    def class_counts(self) -> dict:
        return {
            "real": sum(1 for _, y, _ in self.items if y == 0),
            "spoof": sum(1 for _, y, _ in self.items if y == 1),
        }


def _mounted_dataset_dirs(search: Path) -> list[Path]:
    """Candidate dataset folders under a Kaggle input mount or a plain data folder.

    Kaggle mounts attached datasets as:
      /kaggle/input/datasets/<owner>/<slug>/...   (current layout)
      /kaggle/input/<owner>/<slug>/...            (older layout)
    A local data/ folder just has <slug>/ directly inside it.
    """
    candidates: list[Path] = []

    def add(p: Path) -> None:
        if p.is_dir() and p not in candidates:
            candidates.append(p)

    is_kaggle_input = search.name == "input" and search.parent.name == "kaggle"
    holders: list[Path] = []
    if is_kaggle_input:
        if (search / "datasets").is_dir():
            holders.append(search / "datasets")
        holders.append(search)
    for holder in holders:
        for owner in sorted(p for p in holder.iterdir() if p.is_dir()):
            if owner.name == "datasets":
                continue
            subdirs = sorted(p for p in owner.iterdir() if p.is_dir())
            for slug in subdirs:
                add(slug)
            if not subdirs:
                add(owner)
    if not is_kaggle_input:
        for child in sorted(p for p in search.iterdir() if p.is_dir()):
            add(child)
            for sub in sorted(p for p in child.iterdir() if p.is_dir()):
                add(sub)
    return candidates


def find_cross_dataset_dirs(search_dir: str | os.PathLike, exclude: list[str | os.PathLike]) -> list[dict]:
    """List folders under search_dir that look like a labelled real/spoof dataset."""
    search = Path(search_dir)
    if not search.exists():
        return []
    exclude_resolved = []
    for e in exclude:
        if e is None:
            continue
        try:
            exclude_resolved.append(Path(e).resolve())
        except OSError:
            pass

    def is_excluded(p: Path) -> bool:
        cr = p.resolve()
        return any(cr == ex or _is_within(cr, ex) or _is_within(ex, cr) for ex in exclude_resolved)

    found = []
    for child in _mounted_dataset_dirs(search):
        if is_excluded(child):
            continue
        items = discover_generic(child, split="auto", max_per_class=200, seed=0)
        n_real = sum(1 for _, y, _ in items if y == 0)
        n_spoof = sum(1 for _, y, _ in items if y == 1)
        if n_real >= 5 and n_spoof >= 5:
            found.append({"root": str(child), "real": n_real, "spoof": n_spoof})
    return found
