"""NWPU-RESISC45 at 128×128 — same DataLoader interface as cifar10.py.

31,500 remote-sensing scene images (256×256 RGB), 45 classes, 700 per class
(Cheng et al., Proc. IEEE 2017). Downloaded from the torchgeo Hugging Face
mirror (isaaccorley/resisc45) together with the published train/val/test
split files (18,900/6,300/6,300) of Neumann et al. 2019, "In-domain
representation learning for remote sensing" — a citable split, unlike a
seeded random one.
"""
import os
import urllib.request
import zipfile

from PIL import Image
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset

_HF_BASE = "https://huggingface.co/datasets/isaaccorley/resisc45/resolve/main"
_SPLIT_FILES = {s: f"resisc45-{s}.txt" for s in ("train", "val", "test")}


def download_resisc45(data_root="./data"):
    """Download and extract NWPU-RESISC45 + split files if not present."""
    dest_dir = os.path.join(data_root, "NWPU-RESISC45")
    os.makedirs(data_root, exist_ok=True)
    for fname in _SPLIT_FILES.values():
        path = os.path.join(data_root, fname)
        if not os.path.isfile(path):
            urllib.request.urlretrieve(f"{_HF_BASE}/{fname}", path)
    if os.path.isdir(dest_dir):
        return dest_dir

    zip_path = os.path.join(data_root, "NWPU-RESISC45.zip")
    if not os.path.isfile(zip_path):
        print(f"Downloading RESISC45 (~430 MB) from {_HF_BASE} ...")
        urllib.request.urlretrieve(f"{_HF_BASE}/NWPU-RESISC45.zip", zip_path)
    print("Extracting ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_root)
    print(f"Extracted to {dest_dir}")
    return dest_dir


class _RESISC45Split(Dataset):
    """One split, filenames from the Neumann et al. txt file.

    The class is encoded in the filename (`tennis_court_414.jpg` →
    `tennis_court`); labels index the sorted class-directory list so the
    mapping is identical across splits.
    """

    def __init__(self, image_dir, split_path, transform):
        self.transform = transform
        classes = sorted(d for d in os.listdir(image_dir)
                         if os.path.isdir(os.path.join(image_dir, d)))
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples = []
        with open(split_path) as f:
            for line in f:
                fname = line.strip()
                if not fname:
                    continue
                cls = fname.rsplit("_", 1)[0]
                self.samples.append(
                    (os.path.join(image_dir, cls, fname), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def get_resisc45_loaders(data_root="./data", batch_size=64, num_workers=4, seed=42,
                         augment=False, random_erasing=0.0, randaugment=False):
    """RESISC45 dataloaders at 128×128, [0,1]. Same interface as cifar10.

    Args:
        augment: when True, apply train-ONLY augmentation (Resize(144) +
                 RandomCrop(128) + horizontal AND vertical flips — aerial
                 imagery is flip-invariant, the eurosat.py convention).
                 Val/test always use the clean Resize(128) transform.
        random_erasing: probability p for T.RandomErasing (Cutout) appended to
                 the train transform after ToTensor. Only active when
                 augment=True and p>0. Train-ONLY. value=0 keeps pixels in [0,1].
        randaugment: when True (and augment=True), insert T.RandAugment()
                 (default 2 ops, magnitude 9) before the crop. Train-ONLY.

    Returns:
        train_dl, val_dl, test_dl   (published 18,900/6,300/6,300 split)
    """
    image_dir = download_resisc45(data_root)

    eval_transform = T.Compose([
        T.Resize(128, interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),  # [0, 1]
    ])
    if augment:
        train_tfms = [
            T.Resize(144, interpolation=T.InterpolationMode.BILINEAR),
        ]
        if randaugment:
            train_tfms.append(T.RandAugment())
        train_tfms += [
            T.RandomCrop(128),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ToTensor(),  # [0, 1]
        ]
        if random_erasing > 0:
            train_tfms.append(T.RandomErasing(p=random_erasing, value=0))
        train_transform = T.Compose(train_tfms)
    else:
        train_transform = eval_transform

    splits = {
        s: _RESISC45Split(image_dir, os.path.join(data_root, _SPLIT_FILES[s]),
                          train_transform if s == "train" else eval_transform)
        for s in ("train", "val", "test")
    }

    train_dl = DataLoader(splits["train"], batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=True, drop_last=True)
    val_dl = DataLoader(splits["val"], batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(splits["test"], batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl


if __name__ == "__main__":
    train_dl, val_dl, test_dl = get_resisc45_loaders(data_root="./data")
    images, labels = next(iter(train_dl))
    print(f"Train batch shape: {images.shape}")   # expect (64, 3, 128, 128)
    print(f"Split sizes: {len(train_dl.dataset)}/{len(val_dl.dataset)}/{len(test_dl.dataset)}")
    print(f"Label range: [{labels.min()}, {labels.max()}] (45 classes)")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print("RESISC45 loaders OK.")
