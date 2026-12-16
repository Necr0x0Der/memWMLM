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
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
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

## 5. Оценка первого этапа на 1 024 вопросах TriviaQA

После раздела 4 дождаться строки `saved` в журнале обучения. При `selected: true`
trainer обновляет лучшие веса в памяти, а при `saved` подтверждает запись файла.
Для оценки достаточно `stage1/record.pt`. Второй этап пока пропускаем.

### 5.1. Генерация ответов на GPU

Из корня репозитория в новом терминале задать переменные и проверить файлы.
Если при обучении использовался другой каталог, указать его в `OUT`.

```bash
export OUT=runs/compact-searchable-memory/repro-24-seed0-mb4
export DATA=runs/counterfactual/data
export STAGE=stage1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
set -o pipefail

ls -lh "$OUT/$STAGE/record.pt" "$DATA/eval.jsonl" runs/delta-rule/banks-v2/calibration.jsonl
```

Если все файлы на месте, запустить генерацию. На RTX 3090 начинаем с batch 16.
Для новых весов использовать отдельный каталог результатов. При повторном запуске
`eval.py` пропускает уже записанные ID вопросов без проверки идентичности весов.

```bash
.venv/bin/python -u experiments/issue-22-record-fidelity/eval.py \
  --checkpoint "$OUT/$STAGE/record.pt" --data counterfactual \
  --cf-dir "$DATA" --banks-dir runs/delta-rule/banks-v2 \
  --conditions record,same_type_record,nonsense_record,null_record,shuffled_record,no_record,closed_book,text_passage \
  --batch-size 16 --max-new-tokens 32 --reconstruct 64 \
  --output-dir "$OUT/$STAGE/eval" 2>&1 | tee -a "$OUT/$STAGE/eval.log"
```

### 5.2. Подсчёт EM и follow на CPU

Если ответы уже получены, сразу выполнить блок ниже. В новом терминале
по умолчанию используются пути из раздела 5.1 и этап `stage1`. Блок проверяет
совпадение ID вопросов во всех восьми условиях и отдельно считает долю точных
реконструкций первых 64 абзацев. Сводка сохраняется в `$OUT/stage1/summary.json`.

```bash
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ.get('OUT', 'runs/compact-searchable-memory/repro-24-seed0-mb4'))
stage = root / os.environ.get('STAGE', 'stage1')
data = Path(os.environ.get('DATA', 'runs/counterfactual/data'))
predictions = stage / 'eval'

def read_rows(path):
    # Unicode line separators inside JSON strings belong to the passage.
    rows = []
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f'{path}:{number}:{exc.colno} {exc.msg}') from exc
    return rows

def percent(rows, key):
    return round(100 * sum(r[key] for r in rows) / len(rows), 2) if rows else None

ids = [r['question_id'] for r in read_rows(data / 'eval.jsonl')]
assert len(ids) == len(set(ids)) == 1024, 'Expected 1024 distinct eval questions'
summary = {}
for condition in ('record', 'same_type_record', 'nonsense_record', 'null_record',
                  'shuffled_record', 'no_record', 'closed_book', 'text_passage'):
    rows = read_rows(predictions / f'{condition}.jsonl')
    assert len(rows) == len(ids) and {r['question_id'] for r in rows} == set(ids), (condition, len(rows))
    result = {'n': len(rows), 'original_answer_em': percent(rows, 'exact_match')}
    if condition in ('same_type_record', 'nonsense_record'):
        valid = [r for r in rows if r['cf_valid']]
        result.update(follow_all=percent(rows, 'cf_follow_exact_match'), n_valid=len(valid),
                      follow_valid=percent(valid, 'cf_follow_exact_match'))
    summary[condition] = result

rec = read_rows(predictions / 'reconstructions.jsonl')
assert [r['question_id'] for r in rec] == ids[:64], 'Check reconstruction sample'
exact = sum(r['reconstruction'].strip() == r['passage'].strip() for r in rec)
summary['reconstructions'] = {'n': len(rec), 'exact': exact, 'exact_percent': round(100 * exact / len(rec), 2)}
report = json.dumps(summary, indent=2)
(stage / 'summary.json').write_text(report + '\n', encoding='utf-8')
print(report)
PY
```

### 5.3. Сравнение с отчётом #24

Все доли в сводке приведены в процентах. Для двух условий с заменами
`exact_match` в консоли и `original_answer_em` в сводке показывают, как часто
модель назвала **старый** ответ. Следование **новому** ответу измеряет
`follow_all` по всем 1 024 вопросам. Для подмножества корректных замен
отдельно приведены `n_valid` и `follow_valid`.

| Метрика в summary.json | #24 после 40 000 шагов | #24 после продолжения |
|---|---:|---:|
| `record.original_answer_em` | 45,4% | 45,0% |
| `same_type_record.follow_all` | 68,8% | 73,9% |
| `nonsense_record.follow_all` | 77,9% | 81,2% |
| `null_record.original_answer_em` | 8,8% | 17,4% |
| `shuffled_record.original_answer_em` | 5,6% | 4,6% |

Первый этап сравнивать прежде всего с первой колонкой результатов #24.
Сопоставить правильную запись с пустой, чужой и текстом в контексте.
Результаты eval служат для отчёта. Выбор весов делаем по validation.

Сохранить для каждого оценённого этапа `record.pt`, `record.log.json`,
журналы обучения и оценки, каталог `eval/` с предсказаниями и метаданными,
`summary.json`, а также manifests, разметку типов, окружение, commit/diff
и этот runbook.

## 6. Второй этап при воспроизведении полного протокола #24

Для полного повтора #24 продолжить обучение ещё 40 000 шагов от лучших весов
первого этапа с новым оптимизатором. Для проверки A/B с весами первого этапа
этот раздел можно пропустить.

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

Для оценки продолжения повторить разделы 5.1 и 5.2, заменив строку
`export STAGE=stage1` на `export STAGE=stage2`. Результат появится в
`$OUT/stage2/summary.json`. Чтобы собрать обе сводки в прежнем общем формате,
после оценки обоих этапов выполнить команду ниже.

```bash
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['OUT'])
summary = {s: json.loads((root / s / 'summary.json').read_text()) for s in ('stage1', 'stage2')}
(root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
PY
```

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
