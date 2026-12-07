"""Реализуйте TIGER. Сохраните сигнатуры из API.md. Архитектуру заготовок можно менять."""
from collections.abc import Callable, Iterator
from typing import Self

import torch
from torch import Tensor, nn

Code = tuple[int, ...]


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """По x[N,D] и codebooks[L,K,D] вернуть индексы [N,L] и суммы [N,D]."""
    # TODO: На каждом уровне ищите ближайший вектор к текущему остатку.
    raise NotImplementedError('implement residual_quantize')


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    """Дополнить код номером фильма в группе, начиная с нуля."""
    # TODO: Отсортируйте фильмы с одинаковым кодом по числовому item_id.
    raise NotImplementedError('implement make_semantic_ids')


def beam_search(step: Callable[[Code], Tensor], valid_ids: list[Code],
                beam_size: int, k: int) -> list[Code]:
    """Найти полные коды из каталога, начиная с префикса ()."""
    # TODO: Примените log_softmax ко всему словарю, затем выберите допустимые токены.
    raise NotImplementedError('implement beam_search')


class RQVAE(nn.Module):
    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim, latent_dim), nn.ReLU(),
                                     nn.Linear(latent_dim, latent_dim))
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks, std=0.02)
        self.decoder = nn.Linear(latent_dim, feature_dim)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Вернуть восстановленные признаки, коды и потери квантования (скаляр)."""
        # TODO: Квантуйте выход энкодера. Учтите, куда должны идти градиенты
        # через straight-through estimator, codebook loss и commitment loss.
        raise NotImplementedError('connect encoder, quantizer and decoder')


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size: int, hidden: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden)
        self.encoder = nn.GRU(hidden, hidden, batch_first=True)
        self.decoder = nn.GRU(hidden, hidden, batch_first=True)
        self.output = nn.Linear(hidden, vocab_size)

    def forward(self, source: Tensor, decoder_input: Tensor) -> Tensor:
        """По батчам токенов [B,S] и [B,T] вернуть логиты [B,T,V]."""
        # TODO: Передайте представление истории декодеру. Используйте BOS
        # для пустой истории и в начале сдвинутого целевого кода.
        raise NotImplementedError('connect sequence encoder and decoder')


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

    def fit(self, catalog: dict[int, list[float]], histories: list[list[int]],
            epochs: int = 1) -> Self:
        """Обучить токенизатор на признаках, а Transformer на историях."""
        # TODO: Задайте seed до создания моделей. При квантовании запомните,
        # какой фильм соответствует каждой строке, и постройте оба словаря кодов.
        # В next_item_examples пропустите пустые истории. Подайте в декодер
        # сдвинутые коды, используйте cross-entropy и верните self.
        raise NotImplementedError('complete TIGER.fit in submission.py')

    def recommend(self, history: list[int], k: int) -> list[int]:
        """Вернуть min(k, len(catalog)) разных ID по убыванию оценки."""
        # TODO: В режиме eval без градиентов закодируйте историю один раз.
        # В step(prefix) верните логиты для всего словаря на текущей позиции,
        # в том числе для последнего токена кода. Переведите найденные коды в ID.
        # Если рекомендаций мало, повторите поиск с более широким лучом.
        raise NotImplementedError('complete TIGER.recommend in submission.py')
