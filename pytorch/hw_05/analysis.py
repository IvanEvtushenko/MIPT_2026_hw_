"""Данные для REPORT.md: статистика токенизатора и разбор одного запроса TIGER против BERT4Rec.

Пример: python3 analysis.py --epochs 8 --seed 42 --split test --query 0
Обучает TIGER с теми же seed и числом эпох, что и в run.py, поэтому модель та же.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from run import evaluate, load_data
from seq_baselines import load_baseline
from submission import TIGER


def beam_trace(model: TIGER, history: list[int], target_code: tuple[int, ...]) -> tuple[int, list[list]]:
    """Тот же лучевой поиск, что в beam_search, но с записью луча на каждом шаге.

    Возвращает последний шаг (1..длина кода), на котором префикс кода цели ещё был в луче
    (0 — выпал на первом шаге), и лучи по шагам.
    """
    step = model._step_function(history)
    allowed = {}
    for code in model.valid_ids:
        for position in range(len(code)):
            allowed.setdefault(code[:position], set()).add(code[position])
    beams, survived, history_of_beams = [((), 0.0)], 0, []
    for depth in range(len(target_code)):
        candidates = []
        for prefix, score in beams:
            log_probs = torch.log_softmax(step(prefix).float(), dim=-1)
            for token in allowed[prefix]:
                candidates.append((prefix + (token,), score + log_probs[token].item()))
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        beams = candidates[:model.config['beam_size']]
        history_of_beams.append([[list(code), round(score, 3)] for code, score in beams[:5]])
        if any(code == target_code[:depth + 1] for code, _ in beams):
            survived = depth + 1
        else:
            break
    return survived, history_of_beams


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument('--data-dir', type=Path, default=root / 'data')
    parser.add_argument('--checkpoint-dir', type=Path, default=root / 'checkpoints')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--query', type=int, default=None,
                        help='номер запроса; по умолчанию первый, где цель есть в десятке BERT4Rec, но не TIGER или наоборот')
    parser.add_argument('--out', type=Path, default=root / 'results' / 'analysis.json')
    args = parser.parse_args()

    catalog, histories, queries = load_data(args.data_dir, (args.split,))
    start = time.perf_counter()
    tiger = TIGER(seed=args.seed).fit(catalog, histories, epochs=args.epochs)
    fit_minutes = (time.perf_counter() - start) / 60
    bert = load_baseline('bert4rec', args.checkpoint_dir, catalog)

    examples = queries[args.split]
    start = time.perf_counter()
    tiger_scores = evaluate(tiger, examples, catalog)
    eval_seconds = time.perf_counter() - start
    chosen = args.query
    if chosen is None:
        for index, (history, target) in enumerate(examples):
            in_tiger = target in tiger.recommend(history, 10)
            in_bert = target in bert.recommend(history, 10)
            if in_tiger != in_bert:
                chosen = index
                break
        chosen = 0 if chosen is None else chosen
    history, target = examples[chosen]
    tiger_top = tiger.recommend(history, 10)
    bert_top = bert.recommend(history, 10)
    target_code = tiger.semantic_ids[target]
    survived, beams = beam_trace(tiger, history, target_code)

    result = {
        'config': tiger.config, 'seed': args.seed, 'epochs': args.epochs,
        'fit_minutes': round(fit_minutes, 2), 'train_loss_by_epoch': [round(x, 4) for x in tiger.losses],
        'tiger_scores': {args.split: tiger_scores}, 'eval_seconds': round(eval_seconds, 1),
        'tokenizer': tiger.stats,
        'query': {
            'split': args.split, 'index': chosen,
            'last_history_items': history[-5:], 'history_length': len(history), 'target': target,
            'target_code': list(target_code),
            'tiger_top10': tiger_top, 'tiger_rank': tiger_top.index(target) + 1 if target in tiger_top else None,
            'bert4rec_top10': bert_top, 'bert4rec_rank': bert_top.index(target) + 1 if target in bert_top else None,
            'target_prefix_survived_steps': survived, 'code_length': len(target_code),
            'beam_top5_by_step': beams,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
