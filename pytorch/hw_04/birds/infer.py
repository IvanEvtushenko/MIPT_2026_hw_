"""Загрузка модели, обычный и ускоренный инференс, постобработка логитов в маски."""
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.fx.experimental.optimization import fuse

from .model import build_model


def load_model(weights, device):
    """Чекпойнт хранит веса и конфиг обучения, поэтому отдельный файл конфига для инференса не нужен."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    cfg.model.pretrained = False
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), cfg


def make_fast(model):
    """Ускоренный вариант той же модели: BatchNorm вшит в свёртки, формат channels_last, веса в float16."""
    fast = fuse(model.eval()).to(memory_format=torch.channels_last)
    return fast.half() if next(model.parameters()).is_cuda else fast


@torch.inference_mode()
def forward_logits(model, images, tta=False):
    """Прямой проход. Тип и формат входа подстраиваются под модель (обычную или ускоренную).

    tta=True усредняет логиты с прогоном зеркально отражённой картинки.
    """
    weight = next(model.parameters())
    images = images.to(weight.device, weight.dtype, non_blocking=True)
    if weight.dtype == torch.float16:
        images = images.contiguous(memory_format=torch.channels_last)
    logits = model(images).float()
    if tta:
        logits = (logits + model(images.flip(3)).float().flip(3)) / 2
    return logits


def logits_to_mask(logits, size, threshold=0.5):
    """Постобработка одного примера: логиты одного канала -> исходный размер картинки -> порог по вероятности."""
    logits = F.interpolate(logits[None, None], size=tuple(size), mode="bilinear", align_corners=False)[0, 0]
    return torch.sigmoid(logits) > threshold


def level_index(cfg, level=None):
    return list(cfg.data.levels).index(cfg.data.main_level if level is None else level)


def final_channels(cfg, level=None):
    """Каналы, из которых собирается итоговая маска: их логиты усредняются.

    По умолчанию это data.predict_levels из конфига, а если его нет — один канал main_level.
    Явно заданный level оставляет один канал этого уровня.
    """
    levels = list(cfg.data.levels)
    chosen = [level] if level is not None else cfg.data.get("predict_levels", [cfg.data.main_level])
    return [levels.index(item) for item in chosen]


@torch.inference_mode()
def evaluate_loader(model, loader, cfg, tta=False):
    """Средний IoU по изображениям в исходном разрешении, отдельно для каждого уровня маски."""
    from .metrics import iou
    levels = list(cfg.data.levels)
    sums, count = [0.0] * len(levels), 0
    for images, masks, _ in loader:
        logits = forward_logits(model, images, tta)
        for i, mask in enumerate(masks):
            mask = mask.to(logits.device)
            for k, level in enumerate(levels):
                sums[k] += iou(logits_to_mask(logits[i, k], mask.shape), mask >= level)
            count += 1
    return {level: total / count for level, total in zip(levels, sums)}


@torch.inference_mode()
def evaluate_final(model, loader, cfg, tta=False, level=None, rules=(1, 128, 255)):
    """Средний IoU итоговой маски против разметки, бинаризованной по каждому из правил rules (значение >= порога)."""
    from .metrics import iou
    channels = final_channels(cfg, level)
    sums, count = {rule: 0.0 for rule in rules}, 0
    for images, masks, _ in loader:
        logits = forward_logits(model, images, tta)[:, channels].mean(dim=1)
        for i, mask in enumerate(masks):
            mask = mask.to(logits.device)
            prediction = logits_to_mask(logits[i], mask.shape)
            for rule in rules:
                sums[rule] += iou(prediction, mask >= rule)
            count += 1
    return {rule: total / count for rule, total in sums.items()}
