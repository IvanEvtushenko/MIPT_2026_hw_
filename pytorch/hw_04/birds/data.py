"""Поиск пар «картинка — маска», чтение файлов, аугментации и Dataset."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def find_images(images_dir):
    """Относительные пути всех картинок в папке, по алфавиту."""
    images_dir = Path(images_dir)
    return sorted(p.relative_to(images_dir) for p in images_dir.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def find_pairs(split_dir):
    """Пары (картинка, маска, относительный путь) для сплита с папками images и gt."""
    split_dir = Path(split_dir)
    pairs = []
    for rel in find_images(split_dir / "images"):
        mask_path = (split_dir / "gt" / rel).with_suffix(".png")
        if mask_path.is_file():
            pairs.append((split_dir / "images" / rel, mask_path, rel))
    if not pairs:
        raise FileNotFoundError(f"в {split_dir} нет пар images/gt")
    return pairs


def read_image(path):
    """Картинка в RGB: одноканальные и с альфа-каналом приводятся к трём каналам."""
    with Image.open(path) as image:
        return image.convert("RGB")


def read_mask(path):
    """Маска как двумерный uint8. У многоканального файла берётся первый канал."""
    with Image.open(path) as image:
        mask = np.array(image)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(np.uint8)


def to_levels(mask, levels):
    """Маска со значениями 0..255 -> по одному бинарному каналу на каждый порог из levels."""
    return torch.stack([mask >= level for level in levels]).float()


def build_train_transform(size, aug):
    steps = []
    if aug.get("rotate"):
        steps.append(v2.RandomRotation(aug["rotate"]))
    if aug.get("crop_scale"):
        steps.append(v2.RandomResizedCrop((size, size), scale=tuple(aug["crop_scale"]), ratio=(3 / 4, 4 / 3),
                                          antialias=True))
    else:
        steps.append(v2.Resize((size, size), antialias=True))
    if aug.get("hflip"):
        steps.append(v2.RandomHorizontalFlip())
    if aug.get("color_jitter"):
        j = aug["color_jitter"]
        steps.append(v2.ColorJitter(brightness=j, contrast=j, saturation=j, hue=min(0.05, j / 4)))
    return v2.Compose(steps + normalize_steps())


def build_eval_transform(size):
    return v2.Compose([v2.Resize((size, size), antialias=True)] + normalize_steps())


def normalize_steps():
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]


class TrainDataset(Dataset):
    """Картинка и маска проходят одни и те же геометрические аугментации. Цель — каналы по порогам levels."""

    def __init__(self, split_dir, size, levels, aug, limit=None):
        self.pairs = find_pairs(split_dir)[:limit]
        self.levels = list(levels)
        self.transform = build_train_transform(size, aug)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path, _ = self.pairs[index]
        image = tv_tensors.Image(read_image(image_path))
        mask = tv_tensors.Mask(torch.from_numpy(read_mask(mask_path)))
        # Уровень «есть» у картинки, если в её маске встречается такое значение. Например, у части масок
        # максимум 204: канал «= 255» для них пуст не потому, что птицы нет, а потому что такого значения нет вовсе.
        present = torch.tensor([float(mask.max() >= level) for level in self.levels])
        image, mask = self.transform(image, mask)
        return image.as_subclass(torch.Tensor), to_levels(mask.as_subclass(torch.Tensor), self.levels), present


class EvalDataset(Dataset):
    """Картинка приводится к размеру модели, маска остаётся в исходном разрешении: IoU считается по нему."""

    def __init__(self, split_dir, size):
        self.pairs = find_pairs(split_dir)
        self.transform = build_eval_transform(size)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path, rel = self.pairs[index]
        image = self.transform(tv_tensors.Image(read_image(image_path))).as_subclass(torch.Tensor)
        return image, torch.from_numpy(read_mask(mask_path)), str(rel)


class ImageFolderDataset(Dataset):
    """Папка с картинками без масок: для предсказаний на новых данных."""

    def __init__(self, images_dir, size):
        self.images_dir = Path(images_dir)
        self.rels = find_images(self.images_dir)
        if not self.rels:
            raise FileNotFoundError(f"в {self.images_dir} нет картинок")
        self.transform = build_eval_transform(size)

    def __len__(self):
        return len(self.rels)

    def __getitem__(self, index):
        rel = self.rels[index]
        pil = read_image(self.images_dir / rel)
        image = self.transform(tv_tensors.Image(pil)).as_subclass(torch.Tensor)
        return image, (pil.height, pil.width), str(rel)


def collate_keep_lists(batch):
    """Картинки складываются в тензор, остальное (маски разного размера, пути) остаётся списками."""
    images, second, third = zip(*batch)
    return torch.stack(images), list(second), list(third)
