"""Средний IoU по правилам задания.

Модель на сплите:        python evaluate.py --weights runs/exp3_resnet50/best.pt --data-root data --split val
Уже сохранённые маски:   python evaluate.py --pred-dir predictions --gt-dir data/val/gt
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from birds.data import EvalDataset, collate_keep_lists, find_images, read_mask
from birds.infer import evaluate_final, load_model, make_fast
from birds.metrics import iou


def score_saved_masks(pred_dir, gt_dir, level):
    """Сравнение PNG-масок из pred_dir с разметкой из gt_dir по одинаковым относительным путям."""
    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    rels = find_images(gt_dir)
    total = 0.0
    for rel in rels:
        truth = torch.from_numpy(read_mask(gt_dir / rel)) >= level
        pred_path = (pred_dir / rel).with_suffix(".png")
        prediction = torch.from_numpy(read_mask(pred_path)) > 127 if pred_path.is_file() else torch.zeros_like(truth)
        total += iou(prediction, truth)
    return total / len(rels), len(rels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split", default="val")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fast", action="store_true", help="ускоренный инференс (см. benchmark.py)")
    parser.add_argument("--tta", action="store_true", help="усреднять с зеркально отражённой картинкой")
    parser.add_argument("--pred-dir", help="папка с готовыми масками: тогда модель не запускается")
    parser.add_argument("--gt-dir")
    parser.add_argument("--level", type=int, help="один канал модели вместо predict_levels из конфига: 1, 128, 204 или 255")
    parser.add_argument("--rule", type=int, default=255, help="правило бинаризации разметки: птица — значение >= rule")
    args = parser.parse_args()

    if args.pred_dir:
        mean_iou, count = score_saved_masks(args.pred_dir, args.gt_dir, args.rule)
        print(f"средний IoU {mean_iou:.4f} на {count} изображениях (разметка: значение >= {args.rule})")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.weights, device)
    if args.fast:
        model = make_fast(model)
    dataset = EvalDataset(Path(args.data_root) / args.split, cfg.data.size)
    loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate_keep_lists, num_workers=cfg.data.num_workers)
    rules = sorted({1, 128, 255, args.rule})
    result = evaluate_final(model, loader, cfg, args.tta, args.level, rules)
    used = [args.level] if args.level else list(cfg.data.get("predict_levels", [cfg.data.main_level]))
    print(f"{args.split}: {len(dataset)} изображений, устройство {device}, {'ускоренный' if args.fast else 'обычный'} инференс, "
          f"каналы итоговой маски: {used}")
    print(f"средний IoU {result[args.rule]:.4f} (разметка: значение >= {args.rule})")
    for rule in rules:
        if rule != args.rule:
            print(f"  для справки, разметка >= {rule}: {result[rule]:.4f}")


if __name__ == "__main__":
    main()
