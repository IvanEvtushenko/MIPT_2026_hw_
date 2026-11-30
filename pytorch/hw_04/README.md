# ДЗ 4: сегментация птиц на U-Net

Общая домашка курсов «Инструменты ML и DL» и «Практический ML». Условие: [урок на Степике](https://stepik.org/lesson/2589375/step/1).

По фото предсказывается бинарная маска птицы. Модель — U-Net: энкодер ResNet из `torchvision`, предобученный на ImageNet, декодер написан вручную и учится с нуля. Обучение идёт только на train.

- Лучшая модель: `exp3_resnet50`, средний IoU на val **0,836** (1 406 изображений).
- Веса: [best.pt](https://github.com/IvanEvtushenko/MIPT_2026_hw_/releases/download/hw4-weights/best.pt), 125 МБ, релиз `hw4-weights` этого репозитория.
- Фактический конфиг её обучения: [runs/exp3_resnet50/config.yaml](runs/exp3_resnet50/config.yaml). Он же сохранён внутри файла весов.
- Отчёт: [report.md](report.md). Ответы на контрольные вопросы: [answers.md](answers.md).

## Что где лежит

| Путь | Что внутри |
|---|---|
| `birds/data.py` | поиск пар, чтение картинок и масок, аугментации, Dataset |
| `birds/model.py` | U-Net: энкодер, декодер, skip connections |
| `birds/losses.py`, `birds/metrics.py` | BCE + Dice, IoU по правилам задания |
| `birds/infer.py` | загрузка весов, прямой проход, постобработка, ускоренный вариант модели |
| `train.py` | обучение и валидация, лучший чекпойнт, TensorBoard |
| `evaluate.py` | средний IoU: по модели или по готовым маскам |
| `predict.py` | маски для папки с картинками без разметки |
| `benchmark.py` | сравнение обычного и ускоренного инференса |
| `configs/` | YAML-конфиги трёх экспериментов |
| `runs/<эксперимент>/` | сохранённые результаты: `config.yaml`, `history.csv`, `metrics.json`, лог, TensorBoard |

## Установка

Проверено на Python 3.12, Ubuntu, NVIDIA RTX 3060 12 ГБ.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Данные: распаковать архив из условия так, чтобы появилась папка `data/` с `train/` и `val/`.

```bash
unzip data.zip
```

## Обучение

```bash
python train.py --config configs/exp1_baseline.yaml --data-root data --runs-dir runs
python train.py --config configs/exp2_dice_aug.yaml --data-root data --runs-dir runs
python train.py --config configs/exp3_resnet50.yaml --data-root data --runs-dir runs
```

Любой параметр конфига можно поменять из командной строки, например `train.epochs=3 data.size=256`. В `runs/<имя>/` пишутся фактический конфиг, `history.csv`, лучший чекпойнт `best.pt` (по IoU на val) и логи TensorBoard:

```bash
tensorboard --logdir runs
```

Seed фиксирован (42). На RTX 3060 эксперименты занимают примерно 8, 23 и 30 минут.

## Оценка на val

Скачать веса и положить в `runs/exp3_resnet50/best.pt`:

```bash
mkdir -p runs/exp3_resnet50
wget -O runs/exp3_resnet50/best.pt https://github.com/IvanEvtushenko/MIPT_2026_hw_/releases/download/hw4-weights/best.pt
```

```bash
python evaluate.py --weights runs/exp3_resnet50/best.pt --data-root data --split val
```

Ожидаемый вывод: `средний IoU 0.8358 (разметка: значение >= 255)`. IoU считается в исходном разрешении каждой картинки. Если обе маски пустые, IoU = 1, если пустая только одна, IoU = 0. Итог — среднее по изображениям.

## Маски для новой папки

```bash
python predict.py --weights runs/exp3_resnet50/best.pt --images-dir path/to/test/images --out-dir predictions
```

Папка может иметь любую вложенность (`<птица>/<имя>.jpg`). Маска сохраняется по тому же относительному пути с расширением `.png`: 255 — птица, 0 — фон, размер как у исходной картинки. Если разметка есть, IoU по готовым маскам считается так:

```bash
python evaluate.py --pred-dir predictions --gt-dir path/to/test/gt
```

## Ускоренный инференс

```bash
python benchmark.py --weights runs/exp3_resnet50/best.pt --data-root data --split val --out runs/exp3_resnet50/benchmark.json
```

Скрипт сравнивает одну и ту же модель на одном устройстве и одних картинках: обычный PyTorch в float32 против ускоренного варианта (BatchNorm вшит в свёртки, формат `channels_last`, float16). Результат на RTX 3060 — в [report.md](report.md). Ускоренный вариант включается флагом `--fast` в `evaluate.py` и `predict.py`.

## Про значения масок

В условии маска названа бинарной (255 — птица, 0 — фон), но в выданных файлах шесть значений: 0, 51, 102, 153, 204, 255. Поэтому у лучшей модели четыре выходных канала: «значение ≥ 1», «≥ 128», «≥ 204» и «= 255».

Качество на val считается по букве условия: птица — это значение 255. Итоговая маска собирается из двух каналов: логиты «≥ 204» и «= 255» усредняются (`data.predict_levels` в конфиге). Такая маска почти не теряет по правилу «= 255» (0,836 против 0,841 у одного канала), но заметно устойчивее, если проверка бинаризует разметку иначе: по правилу «≥ 128» она даёт 0,870 против 0,835. Подробности — в [report.md](report.md).

Один канал вместо смеси выбирается без переобучения: `--level 255` или `--level 128` в `predict.py` и `evaluate.py`. Правило бинаризации разметки при оценке задаётся флагом `--rule` (по умолчанию 255).

## Использование ИИ

Код и эксперименты подготовлены с использованием Claude Code (Claude Opus 5.5). Самостоятельность 5/10, клодик не до всего догадался сам (ну, у него и не было такой задачи). Ответы на вопросы писал самостоятельно.