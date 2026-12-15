# Воспроизведение компактной записи #24 на GPU

Дата: 2026-12-15. Ветка: `experiment/compact-searchable-memory`.
Все команды выполняются из корня репозитория в Bash через `.venv/bin/python`.
Длительные GPU-запуски выполняет пользователь.

## Цель и границы

Получить checkpoint `RecordMemory` из #22, обученный на смеси TriviaQA с заменами
по #24, для следующей проверки двух независимых фактов в одной записи.
Архитектура не меняется: 16 векторов × 2048 × bf16 = 64 KiB; writer-only LoRA
r16/alpha32, memory tokens и projector. Qwen3-1.7B заморожена, LoRA при чтении
выключена. Потокенный sidecar из `issue-24-sidecar-comparison/train.py` здесь
**не обучаем**: нужный trainer находится в `issue-22-record-fidelity/train.py`.

Источник параметров и исторических результатов:
[отчёт #24](https://github.com/Necr0x0Der/memWMLM/issues/24#issuecomment-7602834324),
`docs/decisions.md`, запись от 11 декабря, и текущий код trainer.

Подтверждено отчётом:

- С нуля: 40 000 шагов, lr `2e-4`, warm-up 100.
- Продолжение от лучшего checkpoint: ещё 40 000 шагов, lr `1e-4`, warm-up 1000,
  **новый оптимизатор**, а не восстановление его состояния.
- Batch 16 = 4 абзаца × (оригинал + две same-type замены + одна nonsense).
- Loss = answer CE + reconstruction CE, обе с коэффициентом 1.
- Выбор по минимальной средней validation answer CE трёх версий.
- Исторически выбраны шаг 38 000 первого этапа и шаг 4000 продолжения.
  Их нельзя принудительно выбирать в новом запуске.

В этом runbook явно фиксируем seed 0, validation subset 512, val batch 32,
clip 1.0 (defaults текущего trainer) и validation каждые 1000 шагов.
Полная историческая CLI и версии библиотек не восстановлены; частота validation
1000 здесь — выбранная настройка воспроизведения, а не подтверждённая цитата.
Без исходных manifests/весов это воспроизведение метода, не гарантия побитового
повтора или метрик 45.0% / 73.9% / 81.2%.

## 1. Окружение и модели

Перенести эту ветку вместе с новыми файлами на GPU-машину. `.venv` между машинами
не копировать. Если её нет, создать `python3 -m venv .venv`. В окружении нужен
PyTorch с CUDA, совместимой с драйвером машины; затем установить проект:

```bash
.venv/bin/python -m pip install -e '.[dev]'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
set -o pipefail
nvidia-smi
.venv/bin/python - <<'PY'
import torch, transformers
print('torch:', torch.__version__, 'transformers:', transformers.__version__)
assert torch.cuda.is_available(), 'CUDA недоступна'
assert torch.cuda.is_bf16_supported(), 'Нужна поддержка bf16'
print(torch.cuda.get_device_name(0))
PY
```

Trainer и labeller читают модели только из локального HF cache. Скачать обе
фиксированные ревизии заранее (нужен интернет); 4B используется только для
разметки типов ответов, а не как обучаемая модель:

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for model, revision in [
    ('Qwen/Qwen3-1.7B', '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'),
    ('Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'),
]:
    snapshot_download(model, revision=revision)
PY
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest experiments/issue-22-record-fidelity/test_record.py -q
```

На одной RTX 3090 (24 GiB) обучение с batch 16 завершилось с CUDA OOM после
шага 150 при вычислении reconstruction CE. Начальная validation с batch 32 прошла.
Для повторного запуска используем `--batch-size 16 --micro-batch-size 4`.
Trainer выбирает те же 16 строк, обрабатывает их по четыре и накапливает градиенты.
Вклад каждой группы в QA и реконструкцию взвешивается отдельно по числу целевых
токенов, включая конец ответа. Clipping, AdamW и scheduler выполняются один раз
на 16 строк. Из-за округления в bf16 траектория обучения может отличаться.
Без `--micro-batch-size` весь batch обрабатывается за один проход.

## 2. Подготовка данных

Предпочтительно перенести исходные `runs/counterfactual/data/`,
`runs/counterfactual/answer_types.json`, `runs/delta-rule/banks-v2/` и
`runs/record-fidelity-trivia/data/` вместе с manifests с машины старого запуска.
Если они доступны, не пересоздавать их; сверить SHA256 с manifests.

Если исходных артефактов нет, нужен официальный **TriviaQA RC** с Wikipedia
evidence. Имеющийся локально TriviaQA-unfiltered не является заменой этому входу.
Поместить распакованный RC в такую структуру:

```text
artifacts/triviaqa/triviaqa-rc/qa/wikipedia-train.json
artifacts/triviaqa/triviaqa-rc/qa/wikipedia-dev.json
artifacts/triviaqa/triviaqa-rc/evidence/wikipedia/...
```

Следующие команды создают данные заново. Выполнять только если соответствующих
каталогов результатов ещё нет: скрипты подготовки могут перезаписать файлы.

```bash
.venv/bin/python experiments/issue-6-delta-rule-memory/prepare_banks.py \
  --rc-dir artifacts/triviaqa/triviaqa-rc \
  --selection overlap --seed 20261111 --eval-size 1024 --calibration-size 1024 \
  --output runs/delta-rule/banks-v2

.venv/bin/python experiments/issue-22-record-fidelity/prepare_trivia_train.py \
  --rc-dir artifacts/triviaqa/triviaqa-rc --banks-dir runs/delta-rule/banks-v2 \
  --seed 20261111 --val-size 1024 --output runs/record-fidelity-trivia/data

# GPU: две классификации каждого ответа Qwen3-4B.
.venv/bin/python experiments/issue-24-sidecar-comparison/type_answers.py \
  --inputs runs/record-fidelity-trivia/data/train.jsonl \
           runs/record-fidelity-trivia/data/val.jsonl runs/delta-rule/banks-v2/eval.jsonl \
  --batch-size 64 --output runs/counterfactual/answer_types.json

.venv/bin/python experiments/issue-24-sidecar-comparison/prepare_counterfactual.py \
  --trivia-dir runs/record-fidelity-trivia/data --banks-dir runs/delta-rule/banks-v2 \
  --types runs/counterfactual/answer_types.json --seed 20261208 \
  --output runs/counterfactual/data
```

Писатель не видит вопрос, но исходный отбор короткого абзаца использует overlap
с вопросом — это сохранённое ограничение #24. Новые замены для train генерируются
на лету. Validation/eval используют фиксированные замены из файлов.
Исторический split не гарантирует отсутствия общих ответов между train и val;
для воспроизведения не меняем его задним числом.

Проверить структуру, разделение question IDs и hashes до GPU-обучения:

```bash
.venv/bin/python - <<'PY'
import hashlib, json
from pathlib import Path
root = Path('runs/counterfactual/data')
manifest = json.loads((root / 'manifest.json').read_text())
ids = {}
for split in ('train', 'val', 'eval'):
    path = root / f'{split}.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['splits'][split]['sha256']
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert rows
    ids[split] = {r['question_id'] for r in rows}
    assert len(ids[split]) == len(rows)
    for r in rows:
        assert r['answer_surface'] in r['passage']
        assert r['answer_type'] in 'ABCDEFGHIJKLMNO'
        for kind in ('same_type', 'nonsense'):
            cf = r['counterfactual'][kind]
            assert cf is not None, (split, r['question_id'], kind)
            assert cf['answer_surface'] in cf['passage']
    print(split, len(rows), 'valid swaps:', {
        kind: sum(r['counterfactual'][kind]['valid'] for r in rows)
        for kind in ('same_type', 'nonsense')})
assert len(ids['val']) >= 512 and len(ids['eval']) == 1024
assert not (ids['train'] & ids['val'] or ids['train'] & ids['eval'] or ids['val'] & ids['eval'])
PY
```

При ошибке остановиться и проверить входные файлы. Невалидные замены учитывать
отдельно при оценке; не фильтровать строки незаметно ради улучшения метрики.

## 3. Пробный запуск и provenance

Для каждого нового воспроизведения использовать новый `OUT`. Эти переменные
нужно снова задать при открытии нового shell; `PYTHONPATH` — из раздела 1.

```bash
export OUT=runs/compact-searchable-memory/repro-24-seed0-mb4
export DATA=runs/counterfactual/data
export CUDA_VISIBLE_DEVICES=0
set -o pipefail
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"
git diff --binary > "$OUT/working-tree.patch"
git status --short > "$OUT/git-status.txt"
.venv/bin/python -m pip freeze > "$OUT/environment.txt"
cp "$DATA/manifest.json" "$OUT/data-manifest.json"
cp experiments/compact-searchable-memory/RUNBOOK.md "$OUT/RUNBOOK.md"

.venv/bin/python -u experiments/issue-22-record-fidelity/train.py \
  --data "$DATA" --mix counterfactual --memory-tokens 16 \
  --steps 2 --batch-size 16 --micro-batch-size 4 --val-rows 8 --val-batch 8 --val-every 1 \
  --seed 0 --output "$OUT/smoke/record.pt" 2>&1 | tee "$OUT/smoke.log"
```

Проверить конечный `saved`, отсутствие NaN/OOM и наличие `smoke/record.pt`.
Это проверка исполнения, не качества. Smoke checkpoint не используется для
инициализации основного обучения. В оценочный набор на этом этапе не смотрим.

Два шага не проверяют пиковое потребление памяти на длинных абзацах. При повторе
после сбоя оставить старый каталог `repro-24-seed0` с журналом. Если данные уже
готовы, достаточно повторить настройку shell и запустить разделы 3 и 4 с новым
`OUT`. Проверить в начале лога `"batch_size": 16, "micro_batch_size": 4`.
Проследить за прохождением шага 200 и первой validation на шаге 1000.
Если снова не хватает памяти при обучении, попробовать `--micro-batch-size 2`
в новом каталоге и зафиксировать этот выбор для обоих этапов.

## 4. Первый этап — 40 000 шагов с нуля

Запускать в устойчивой терминальной сессии, например tmux. Перед запуском
проверить, что выбранный OUT не содержит результата предыдущей попытки.

```bash
.venv/bin/python -u experiments/issue-22-record-fidelity/train.py \
  --data "$DATA" --mix counterfactual --memory-tokens 16 \
  --lora-rank 16 --lora-alpha 32 --lambda-qa 1 --lambda-rec 1 \
  --steps 40000 --batch-size 16 --micro-batch-size 4 --lr 2e-4 --warmup 100 --clip 1 \
  --val-rows 512 --val-batch 32 --val-every 1000 --seed 0 \
  --output "$OUT/stage1/record.pt" 2>&1 | tee "$OUT/stage1.log"
```

**Ограничение текущего trainer:** лучший checkpoint хранится в RAM и записывается
на диск только по завершении всех шагов. Периодического сохранения и resume
optimizer/RNG нет. Прерывание процесса до конца теряет обученные веса этого
этапа; `tee` сохраняет только текстовый журнал. `--init` — инициализация весами,
не полноценный resume. Это нужно учитывать при выборе машины и времени запуска.

## 5. Продолжение — ещё 40 000 шагов

Первый этап должен успешно завершиться. Файл `stage1/record.pt` уже содержит
лучшие веса по validation, а не обязательно веса последнего шага.

```bash
.venv/bin/python -u experiments/issue-22-record-fidelity/train.py \
  --data "$DATA" --mix counterfactual --memory-tokens 16 \
  --lora-rank 16 --lora-alpha 32 --lambda-qa 1 --lambda-rec 1 \
  --init "$OUT/stage1/record.pt" \
  --steps 40000 --batch-size 16 --micro-batch-size 4 --lr 1e-4 --warmup 1000 --clip 1 \
  --val-rows 512 --val-batch 32 --val-every 1000 --seed 0 \
  --output "$OUT/stage2/record.pt" 2>&1 | tee "$OUT/stage2.log"
```

Не останавливать заранее на историческом шаге 4000: это было наблюдением старого
запуска. Скрипт выбирает минимум `select` среди validation-проверок шагов > 0
внутри каждого этапа. Он не включает начальный checkpoint (step 0) в кандидаты.
Поэтому сохранить оба этапа и отдельно сравнить их validation CE; не выбирать
между ними по результатам eval. Для следующего эксперимента заранее фиксируем
правило: меньшая `selected_val_select` из двух этапов, при равенстве — stage1.

## 6. Оценка и сохранение результатов

После окончания обоих этапов оценить оба для сопоставления с историей. Команда
не обучает модель. Новый checkpoint всегда получает отдельную папку eval:
скрипт пропускает уже записанные question IDs, не проверяя идентичность весов.

```bash
for STAGE in stage1 stage2; do
  .venv/bin/python -u experiments/issue-22-record-fidelity/eval.py \
    --checkpoint "$OUT/$STAGE/record.pt" --data counterfactual \
    --cf-dir "$DATA" --banks-dir runs/delta-rule/banks-v2 \
    --conditions record,same_type_record,nonsense_record,null_record,shuffled_record,no_record,closed_book,text_passage \
    --batch-size 32 --max-new-tokens 32 --reconstruct 64 \
    --output-dir "$OUT/$STAGE/eval" 2>&1 | tee "$OUT/$STAGE/eval.log"
done

.venv/bin/python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['OUT'])
summary = {}
for stage in ('stage1', 'stage2'):
    summary[stage] = {}
    for path in sorted((root / stage / 'eval').glob('*.jsonl')):
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        if not rows or 'exact_match' not in rows[0]:
            continue
        assert len(rows) == 1024, (path, len(rows))
        result = {'n': len(rows), 'original_answer_em': 100 * sum(r['exact_match'] for r in rows) / len(rows)}
        if 'cf_follow_exact_match' in rows[0]:
            result['follow_all'] = 100 * sum(r['cf_follow_exact_match'] for r in rows) / len(rows)
            valid = [r for r in rows if r['cf_valid']]
            result['n_valid'] = len(valid)
            result['follow_valid'] = 100 * sum(r['cf_follow_exact_match'] for r in valid) / len(valid) if valid else None
        summary[stage][path.stem] = result
(root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
PY
```

Для swap-условий `exact_match` — ответ на **исходный** вопрос по исходным aliases;
следование замене находится в `cf_follow_exact_match`. Поэтому строка EM,
напечатанная самим eval.py, не является follow rate.

Сохранить оба `record.pt`, `record.log.json`, stdout logs, `summary.json`,
per-question predictions и meta-файлы, manifests и разметку типов, окружение,
commit/diff и этот runbook. Если менялись файлы, не попавшие в git diff
(untracked), приложить их отдельно. Сопоставлять исторические метрики только
после фиксации checkpoint; расхождения описывать, а не подгонять по eval.

Следующий шаг — отдельный протокол A/B на validation без дообучения. Этот запуск
ещё не проверяет несколько независимых фактов, поиск или обновление архива.

## Локальный статус подготовки

На исходной машине отсутствуют RC, banks-v2, данные и checkpoint #24; CUDA
недоступна. Найден cache конфигурации нужной ревизии Qwen3-1.7B. Полноценное
обучение и GPU smoke здесь не запускались. Runbook не означает, что обученные
веса уже получены.

CPU-тесты `test_record.py` проверяют в том числе совпадение потерь и градиентов
с полным батчем при разных длинах ответов и абзацев. Пиковое потребление VRAM
с микробатчами на целевой машине ещё предстоит измерить.
