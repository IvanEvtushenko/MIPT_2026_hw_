"""Сравнение обычного и ускоренного инференса одной и той же модели.

python benchmark.py --weights runs/exp3_resnet50/best.pt --data-root data --split val

Обычный: PyTorch, float32. Ускоренный: BatchNorm вшит в свёртки, channels_last, float16 (birds.infer.make_fast).
Время — только прямой проход модели по заранее собранным батчам на устройстве, после прогрева,
с синхронизацией GPU до и после; берётся медиана нескольких повторов. IoU считается на всём сплите.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from birds.data import EvalDataset, collate_keep_lists
from birds.infer import evaluate_final, forward_logits, load_model, make_fast


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_model(model, batches, device, repeats):
    for batch in batches[:5]:  # прогрев
        forward_logits(model, batch)
    times = []
    for _ in range(repeats):
        sync(device)
        start = time.perf_counter()
        for batch in batches:
            forward_logits(model, batch)
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-images", type=int, default=512, help="сколько картинок участвует в замере времени")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", help="куда сохранить результат в JSON")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.weights, device)
    fast = make_fast(model)
    dataset = EvalDataset(Path(args.data_root) / args.split, cfg.data.size)
    loader = DataLoader(dataset, batch_size=32, collate_fn=collate_keep_lists, num_workers=cfg.data.num_workers)

    count = min(args.num_images, len(dataset))
    timing_loader = DataLoader(Subset(dataset, range(count)), batch_size=args.batch_size, collate_fn=collate_keep_lists)
    batches = [images.to(device) for images, _, _ in timing_loader]  # одни и те же батчи для обоих вариантов

    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "torch": torch.__version__, "weights": args.weights, "input_size": int(cfg.data.size),
              "timing_images": count, "batch_size": args.batch_size, "repeats": args.repeats,
              "iou_images": len(dataset)}
    for name, variant in (("pytorch_fp32", model), ("fast_fused_fp16", fast)):
        seconds = time_model(variant, batches, device, args.repeats)
        result[name] = {"ms_per_image": seconds / count * 1000,
                        "iou": evaluate_final(variant, loader, cfg)[cfg.data.main_level]}
    base, quick = result["pytorch_fp32"], result["fast_fused_fp16"]
    result["speedup_percent"] = (base["ms_per_image"] / quick["ms_per_image"] - 1) * 100
    result["iou_drop"] = base["iou"] - quick["iou"]

    print(f"устройство: {result['device']}, torch {result['torch']}, вход {cfg.data.size}x{cfg.data.size}, "
          f"замер на {count} изображениях батчами по {args.batch_size}, IoU на {len(dataset)}")
    print("| вариант | мс на изображение | IoU |\n|---|---|---|")
    print(f"| PyTorch, float32 | {base['ms_per_image']:.3f} | {base['iou']:.4f} |")
    print(f"| ускоренный | {quick['ms_per_image']:.3f} | {quick['iou']:.4f} |")
    print(f"ускорение {result['speedup_percent']:.1f}%, потеря IoU {result['iou_drop']:.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
