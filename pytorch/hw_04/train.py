"""Обучение U-Net. Пример: python train.py --config configs/exp2_dice_aug.yaml --data-root data --runs-dir runs"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from birds.data import MEAN, STD, EvalDataset, TrainDataset, collate_keep_lists
from birds.infer import evaluate_loader, forward_logits, level_index
from birds.losses import segmentation_loss
from birds.model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log_examples(writer, model, batch, cfg, epoch):
    """Картинка, истинная маска и предсказание главного уровня рядом — для вкладки Images в TensorBoard."""
    images, masks, _ = batch
    images = images[:6]
    k = level_index(cfg)
    probs = torch.sigmoid(forward_logits(model, images)[:, k]).cpu()
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    rows = []
    for image, mask, prob in zip(images, masks, probs):
        truth = torch.nn.functional.interpolate((mask[None, None] >= cfg.data.main_level).float(), size=prob.shape)[0]
        rows.append(torch.cat([(image * std + mean).clamp(0, 1), truth.expand(3, -1, -1),
                               (prob[None] > 0.5).float().expand(3, -1, -1)], dim=2))
    writer.add_images("val/image_truth_prediction", torch.stack(rows), epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("overrides", nargs="*", help="правки конфига вида train.epochs=3")
    args = parser.parse_args()

    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.runs_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")  # фактический конфиг запуска, с правками из командной строки

    data_root = Path(args.data_root)
    train_set = TrainDataset(data_root / "train", cfg.data.size, cfg.data.levels, cfg.aug, cfg.data.get("limit"))
    val_set = EvalDataset(data_root / "val", cfg.data.size)
    train_loader = DataLoader(train_set, batch_size=cfg.train.batch_size, shuffle=True, drop_last=True,
                              num_workers=cfg.data.num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate_keep_lists,
                            num_workers=cfg.data.num_workers, pin_memory=True, persistent_workers=True)
    example_batch = next(iter(val_loader))

    model = build_model(cfg).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW([
        {"params": model.encoder_parameters(), "lr": cfg.train.lr * cfg.train.encoder_lr_mult},
        {"params": model.decoder_parameters(), "lr": cfg.train.lr},
    ], weight_decay=cfg.train.weight_decay)
    total_steps = cfg.train.epochs * len(train_loader)
    warmup_steps = cfg.train.warmup_epochs * len(train_loader)

    def lr_factor(step):  # линейный разогрев, затем косинус до нуля
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    writer = SummaryWriter(run_dir / "tb")
    levels = list(cfg.data.levels)
    history_path = run_dir / "history.csv"
    with history_path.open("w", newline="") as file:
        csv.writer(file).writerow(["epoch", "train_loss", "val_iou"] + [f"val_iou_ge{level}" for level in levels]
                                  + ["lr", "seconds"])

    best_iou, best_epoch, step = -1.0, 0, 0
    for epoch in range(1, cfg.train.epochs + 1):
        start = time.time()
        model.train()
        loss_sum = 0.0
        for images, targets, present in train_loader:
            images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            # при skip_missing_levels канал не учится на картинках, в маске которых его значения нет вовсе
            weights = present.to(device) if cfg.loss.get("skip_missing_levels") else None
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            loss = segmentation_loss(logits, targets, cfg.loss.dice_weight, weights)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item()
            step += 1
            if step % 20 == 0:
                writer.add_scalar("train/loss_step", loss.item(), step)
        train_loss = loss_sum / len(train_loader)

        model.eval()
        val_iou = evaluate_loader(model, val_loader, cfg)
        main_iou = val_iou[cfg.data.main_level]
        lr = optimizer.param_groups[1]["lr"]
        seconds = time.time() - start
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/lr", lr, epoch)
        writer.add_scalar("val/iou", main_iou, epoch)
        for level in levels:
            writer.add_scalar(f"val/iou_ge{level}", val_iou[level], epoch)
        if epoch % 3 == 0 or epoch == cfg.train.epochs:
            log_examples(writer, model, example_batch, cfg, epoch)
        with history_path.open("a", newline="") as file:
            csv.writer(file).writerow([epoch, f"{train_loss:.5f}", f"{main_iou:.5f}"]
                                      + [f"{val_iou[level]:.5f}" for level in levels] + [f"{lr:.6g}", f"{seconds:.1f}"])
        marker = ""
        if main_iou > best_iou:  # лучший чекпойнт по IoU на val
            best_iou, best_epoch, marker = main_iou, epoch, " *"
            torch.save({"model": model.state_dict(), "cfg": OmegaConf.to_container(cfg, resolve=True),
                        "epoch": epoch, "val_iou": main_iou}, run_dir / "best.pt")
        print(f"эпоха {epoch:2d}/{cfg.train.epochs} loss {train_loss:.4f} val IoU {main_iou:.4f} "
              f"(по уровням {', '.join(f'{val_iou[level]:.4f}' for level in levels)}) {seconds:.0f} с{marker}", flush=True)

    writer.close()
    (run_dir / "metrics.json").write_text(json.dumps({"name": cfg.name, "best_val_iou": best_iou, "best_epoch": best_epoch,
                                                      "epochs": cfg.train.epochs}, indent=2) + "\n")
    print(f"лучший val IoU {best_iou:.4f} на эпохе {best_epoch}, веса: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
