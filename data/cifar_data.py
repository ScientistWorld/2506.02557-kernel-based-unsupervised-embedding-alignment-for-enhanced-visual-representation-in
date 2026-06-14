import pickle
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def _load_pickle(path: Path):
    with path.open("rb") as f:
        return pickle.load(f, encoding="latin1")


class CifarPickleDataset(Dataset):
    def __init__(self, root, dataset="cifar10", split="test", max_samples=None):
        self.root = Path(root)
        self.dataset = dataset
        self.split = split
        self.images = []
        self.labels = []
        if dataset == "cifar10":
            self.class_names = CIFAR10_CLASSES
            files = ["test_batch"] if split == "test" else [f"data_batch_{i}" for i in range(1, 6)]
            for name in files:
                obj = _load_pickle(self.root / name)
                self.images.extend(obj["data"])
                self.labels.extend(obj["labels"])
        elif dataset == "cifar100":
            meta = _load_pickle(self.root / "meta")
            self.class_names = [name.replace("_", " ") for name in meta["fine_label_names"]]
            obj = _load_pickle(self.root / ("test" if split == "test" else "train"))
            self.images.extend(obj["data"])
            self.labels.extend(obj["fine_labels"])
        else:
            raise ValueError(f"unknown dataset: {dataset}")
        if max_samples:
            self.images = self.images[:max_samples]
            self.labels = self.labels[:max_samples]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        arr = self.images[idx].reshape(3, 32, 32).transpose(1, 2, 0)
        return Image.fromarray(arr), int(self.labels[idx])


def collate_pil(batch):
    images, labels = zip(*batch)
    return list(images), list(labels)

