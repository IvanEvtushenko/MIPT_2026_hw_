"""Реализуйте TIGER. Сохраните сигнатуры из API.md. Архитектуру заготовок можно менять."""
from collections import defaultdict
from collections.abc import Callable, Iterator
import random
from typing import Self

import torch
from torch import Tensor, nn
import torch.nn.functional as F

Code = tuple[int, ...]

# Настройки, которые не передаются через run.py. Меняются в одном месте, чтобы запуски
# отличались ровно одним параметром.
CONFIG = {
    'levels': 3,          # уровни остаточного квантования
    'entries': 32,        # размер словаря на каждом уровне
    'latent_dim': 32,     # размер вектора фильма в RQ-VAE
    'rq_steps': 1500,     # шаги обучения RQ-VAE (полный батч, каталог маленький)
    'rq_lr': 1e-3,
    'beta': 0.25,         # вес commitment loss
    'hidden': 128,        # размер Transformer
    'heads': 4,
    'layers': 2,
    'max_history': 20,    # сколько последних фильмов истории видит модель
    'batch_size': 256,
    'lr': 1e-3,
    'beam_size': 20,
}


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """По x[N,D] и codebooks[L,K,D] вернуть индексы [N,L] и суммы [N,D]."""
    residual = x
    codes, quantized = [], torch.zeros_like(x)
    for book in codebooks:
        distances = ((residual.unsqueeze(1) - book.unsqueeze(0)) ** 2).sum(-1)
        index = distances.argmin(dim=1)  # при равенстве argmin берёт меньший индекс
        chosen = book[index]
        codes.append(index)
        quantized = quantized + chosen
        residual = residual - chosen
    return torch.stack(codes, dim=1).long(), quantized


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    """Дополнить код номером фильма в группе, начиная с нуля."""
    groups: dict[Code, list[int]] = defaultdict(list)
    for item, code in item_codes.items():
        groups[tuple(code)].append(item)
    result = {}
    for code, items in groups.items():
        for position, item in enumerate(sorted(items)):
            result[item] = (*code, position)
    return result


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    """Найти полные коды из каталога, начиная с префикса ()."""
    if not valid_ids or beam_size <= 0 or k <= 0:
        return []
    length = len(valid_ids[0])
    allowed: dict[Code, set[int]] = defaultdict(set)
    for code in valid_ids:
        for position in range(length):
            allowed[code[:position]].add(code[position])
    beams: list[tuple[Code, float]] = [((), 0.0)]
    for _ in range(length):
        candidates = []
        for prefix, score in beams:
            log_probs = torch.log_softmax(step(prefix).float(), dim=-1)
            for token in allowed[prefix]:
                candidates.append((prefix + (token,), score + log_probs[token].item()))
        candidates.sort(key=lambda pair: (-pair[1], pair[0]))
        beams = candidates[:beam_size]
    return [code for code, _ in beams][:min(k, beam_size, len(valid_ids))]


class RQVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, latent_dim), nn.ReLU(),
                                     nn.Linear(latent_dim, latent_dim))
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks, std=0.02)
        self.decoder = nn.Linear(latent_dim, feature_dim)
        self.beta = CONFIG['beta']

    @torch.no_grad()
    def init_codebooks(self, features: Tensor, generator: torch.Generator) -> None:
        """Начальные векторы словарей — случайные остатки фильмов, иначе часть словаря не используется."""
        residual = self.encoder(features)
        for level in range(self.codebooks.shape[0]):
            pick = torch.randperm(residual.shape[0], generator=generator)[:self.codebooks.shape[1]]
            self.codebooks[level, :len(pick)] = residual[pick]
            codes, _ = residual_quantize(residual, self.codebooks[level:level + 1])
            residual = residual - self.codebooks[level][codes[:, 0]]

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Вернуть восстановленные признаки, коды и потери квантования (скаляр)."""
        latent = self.encoder(features)
        codes, _ = residual_quantize(latent.detach(), self.codebooks.detach())
        residual, quantized = latent, torch.zeros_like(latent)
        loss = latent.new_zeros(())
        for level in range(self.codebooks.shape[0]):
            chosen = self.codebooks[level][codes[:, level]]
            # codebook loss двигает словарь к остатку, commitment loss держит энкодер у словаря
            loss = loss + F.mse_loss(chosen, residual.detach()) + self.beta * F.mse_loss(residual, chosen.detach())
            quantized = quantized + chosen
            residual = residual - chosen.detach()
        # straight-through: вперёд идёт квантованный вектор, градиент декодера уходит в энкодер
        straight = latent + (quantized - latent).detach()
        return self.decoder(straight), codes, loss


class Seq2Seq(nn.Module):
    """Transformer encoder-decoder: история в токенах кодов фильмов -> код следующего фильма."""

    def __init__(self, vocab_size: int, hidden: int, code_length: int = 4, max_history: int = 20,
                 heads: int = 4, layers: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden)
        self.item_position = nn.Embedding(max_history + 1, hidden)  # номер фильма в истории
        self.code_position = nn.Embedding(code_length + 1, hidden)  # позиция токена внутри кода
        self.transformer = nn.Transformer(hidden, heads, layers, layers, dim_feedforward=4 * hidden,
                                          dropout=0.1, batch_first=True)
        self.output = nn.Linear(hidden, vocab_size)
        self.code_length = code_length

    def encode(self, source: Tensor, item_pos: Tensor, code_pos: Tensor, padding: Tensor) -> Tensor:
        x = self.embedding(source) + self.item_position(item_pos) + self.code_position(code_pos)
        return self.transformer.encoder(x, src_key_padding_mask=padding)

    def decode(self, memory: Tensor, padding: Tensor, decoder_input: Tensor) -> Tensor:
        length = decoder_input.shape[1]
        positions = torch.arange(length, device=decoder_input.device)
        y = self.embedding(decoder_input) + self.code_position(positions)[None]
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=decoder_input.device)
        out = self.transformer.decoder(y, memory, tgt_mask=mask, tgt_is_causal=True,
                                       memory_key_padding_mask=padding)
        return self.output(out)

    def forward(self, source: Tensor, decoder_input: Tensor, item_pos: Tensor | None = None,
                code_pos: Tensor | None = None, padding: Tensor | None = None) -> Tensor:
        """По батчам токенов [B,S] и [B,T] вернуть логиты [B,T,V]."""
        if item_pos is None:
            item_pos = torch.zeros_like(source)
        if code_pos is None:
            code_pos = torch.zeros_like(source)
        if padding is None:
            padding = torch.zeros_like(source, dtype=torch.bool)
        return self.decode(self.encode(source, item_pos, code_pos, padding), padding, decoder_input)


def next_item_examples(histories: list[list[int]]) -> Iterator[tuple[list[int], int]]:
    """Выдать пару для каждого фильма, включая первый с пустой историей."""
    for items in histories:
        for t, target in enumerate(items):
            yield items[:t], target


class TIGER:
    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.semantic_ids: dict[int, Code] = {}
        self.item_by_id: dict[Code, int] = {}
        self.config = dict(CONFIG)
        self.stats: dict = {}

    # ---------- токены ----------
    def _token(self, position: int, value: int) -> int:
        return self.offsets[position] + value

    def _encode_history(self, history: list[int]) -> tuple[list[int], list[int], list[int]]:
        """Токены истории: последние max_history фильмов, у каждого полный код; пустая история -> BOS."""
        items = [item for item in history if item in self.semantic_ids][-self.config['max_history']:]
        tokens, item_pos, code_pos = [], [], []
        for index, item in enumerate(items, start=1):
            for position, value in enumerate(self.semantic_ids[item]):
                tokens.append(self._token(position, value))
                item_pos.append(index)
                code_pos.append(position + 1)
        if not tokens:
            tokens, item_pos, code_pos = [self.bos], [0], [0]
        return tokens, item_pos, code_pos

    def _batch(self, histories: list[list[int]]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        encoded = [self._encode_history(h) for h in histories]
        width = max(len(tokens) for tokens, _, _ in encoded)
        source = torch.full((len(encoded), width), self.pad, dtype=torch.long)
        item_pos = torch.zeros_like(source)
        code_pos = torch.zeros_like(source)
        for row, (tokens, items, codes) in enumerate(encoded):
            source[row, :len(tokens)] = torch.tensor(tokens)
            item_pos[row, :len(items)] = torch.tensor(items)
            code_pos[row, :len(codes)] = torch.tensor(codes)
        return source, item_pos, code_pos, source.eq(self.pad)

    # ---------- обучение ----------
    def _fit_tokenizer(self, catalog: dict[int, list[float]]) -> None:
        cfg = self.config
        items = sorted(catalog)
        features = torch.tensor([catalog[item] for item in items], dtype=torch.float32)
        generator = torch.Generator().manual_seed(self.seed)
        self.rqvae = RQVAE(features.shape[1], cfg['latent_dim'], cfg['levels'], cfg['entries'])
        self.rqvae.init_codebooks(features, generator)
        optimizer = torch.optim.Adam(self.rqvae.parameters(), lr=cfg['rq_lr'])
        for _ in range(cfg['rq_steps']):
            reconstruction, _, quant_loss = self.rqvae(features)
            loss = F.mse_loss(reconstruction, features) + quant_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.rqvae.eval()
        with torch.no_grad():
            reconstruction, codes, _ = self.rqvae(features)
        # строки codes идут в порядке items, так и сопоставляем фильм и код
        base = {item: tuple(int(v) for v in row) for item, row in zip(items, codes.tolist())}
        self.semantic_ids = make_semantic_ids(base)
        self.item_by_id = {code: item for item, code in self.semantic_ids.items()}
        counts = defaultdict(int)
        for code in base.values():
            counts[code] += 1
        self.stats = {
            'levels': cfg['levels'], 'entries': cfg['entries'],
            'used_per_level': [len(set(codes[:, level].tolist())) for level in range(cfg['levels'])],
            'shared_base_code_share': sum(1 for code in base.values() if counts[code] > 1) / len(base),
            'max_group': max(counts.values()),
            'reconstruction_mse': float(F.mse_loss(reconstruction, features)),
        }

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        """Обучить токенизатор на признаках, а Transformer на историях."""
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        cfg = self.config
        self._fit_tokenizer(catalog)
        sizes = [cfg['entries']] * cfg['levels'] + [max(code[-1] for code in self.semantic_ids.values()) + 1]
        self.position_sizes = sizes
        self.offsets = [sum(sizes[:p]) for p in range(len(sizes))]
        self.bos, self.pad = sum(sizes), sum(sizes) + 1
        self.valid_ids = sorted(self.item_by_id)
        code_length = len(sizes)
        self.model = Seq2Seq(self.pad + 1, cfg['hidden'], code_length, cfg['max_history'],
                             cfg['heads'], cfg['layers'])

        # пары (непустой префикс истории, следующий фильм); фильмы вне каталога пропускаем
        examples = [(h, t) for h, t in next_item_examples(histories) if h and t in self.semantic_ids]
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg['lr'], weight_decay=0.01)
        total_steps = max(1, epochs * ((len(examples) + cfg['batch_size'] - 1) // cfg['batch_size']))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg['lr'], total_steps=total_steps)
        order = random.Random(self.seed)
        self.losses = []
        self.model.train()
        for _ in range(epochs):
            indices = list(range(len(examples)))
            order.shuffle(indices)
            epoch_loss, batches = 0.0, 0
            for start in range(0, len(indices), cfg['batch_size']):
                chunk = [examples[i] for i in indices[start:start + cfg['batch_size']]]
                source, item_pos, code_pos, padding = self._batch([h for h, _ in chunk])
                target = torch.tensor([[self._token(p, v) for p, v in enumerate(self.semantic_ids[t])]
                                       for _, t in chunk])
                decoder_input = torch.cat([torch.full((len(chunk), 1), self.bos), target[:, :-1]], dim=1)
                logits = self.model(source, decoder_input, item_pos, code_pos, padding)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()
                batches += 1
            self.losses.append(epoch_loss / max(1, batches))
        self.model.eval()
        return self

    # ---------- рекомендации ----------
    def _step_function(self, history: list[int]) -> Callable[[Code], Tensor]:
        source, item_pos, code_pos, padding = self._batch([history])
        memory = self.model.encode(source, item_pos, code_pos, padding)
        cache: dict[Code, Tensor] = {}

        def step(prefix: Code) -> Tensor:
            if prefix not in cache:
                tokens = [self.bos] + [self._token(p, v) for p, v in enumerate(prefix)]
                logits = self.model.decode(memory, padding, torch.tensor([tokens]))[0, -1]
                position = len(prefix)
                begin = self.offsets[position]
                cache[prefix] = logits[begin:begin + self.position_sizes[position]]
            return cache[prefix]
        return step

    def recommend(self, history: list[int], k: int) -> list[int]:
        """Вернуть min(k, len(catalog)) разных ID по убыванию оценки."""
        wanted = min(k, len(self.valid_ids))
        if wanted <= 0:
            return []
        with torch.no_grad():
            step = self._step_function(history)
            beam = max(wanted, self.config['beam_size'])
            while True:
                codes = beam_search(step, self.valid_ids, beam, wanted)
                if len(codes) >= wanted or beam >= len(self.valid_ids):
                    break
                beam = min(len(self.valid_ids), beam * 2)
        return [int(self.item_by_id[code]) for code in codes[:wanted]]
