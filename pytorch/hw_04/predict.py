"""Маски для папки с картинками без разметки.

python predict.py --weights runs/exp3_resnet50/best.pt --images-dir path/to/images --out-dir predictions

Структура папки любая: маска сохраняется по тому же относительному пути с расширением .png (255 — птица, 0 — фон).
Если в --images-dir есть подпапка images, а самих картинок нет, берётся она.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from birds.data import ImageFolderDataset, collate_keep_lists, find_images
from birds.infer import final_channels, forward_logits, load_model, logits_to_mask, make_fast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fast", action="store_true", help="ускоренный инференс (см. benchmark.py)")
    parser.add_argument("--tta", action="store_true", help="усреднять с зеркально отражённой картинкой")
    parser.add_argument("--level", type=int, help="один канал модели вместо predict_levels из конфига: 1, 128, 204 или 255")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    if (images_dir / "images").is_dir() and not any(len(rel.parts) == 1 for rel in find_images(images_dir)):
        images_dir = images_dir / "images"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.weights, device)
    if args.fast:
        model = make_fast(model)
    channels = final_channels(cfg, args.level)
    dataset = ImageFolderDataset(images_dir, cfg.data.size)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_keep_lists, num_workers=cfg.data.num_workers)
    out_dir = Path(args.out_dir)
    for images, sizes, rels in loader:
        logits = forward_logits(model, images, args.tta)[:, channels].mean(dim=1)
        for i, (size, rel) in enumerate(zip(sizes, rels)):
            mask = logits_to_mask(logits[i], size).cpu().numpy()
            path = (out_dir / rel).with_suffix(".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)
    print(f"сохранено масок: {len(dataset)}, папка {out_dir}")


if __name__ == "__main__":
    main()
