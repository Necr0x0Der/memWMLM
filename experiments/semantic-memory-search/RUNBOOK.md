# #33: обучение памяти и сравнение с RAG на GPU

Дата: 2026-12-19. Ветка: `experiment/semantic-memory-oracle`.
Все команды выполняются из корня репозитория в Bash через `.venv/bin/python`.
GPU-запуски выполняет пользователь. Здесь обучение не запускалось.

Оформление и порядок взяты из
[compact-searchable-memory/RUNBOOK.md](../compact-searchable-memory/RUNBOOK.md)
и [probe_training/RUNBOOK.md](../issue-12-hidden-state-probes/probe_training/RUNBOOK.md).
Протокол: [PROTOCOL.md](PROTOCOL.md); текущая проверка данных:
[DATA_AUDIT.md](DATA_AUDIT.md).

## Что можно запустить сейчас

Исполнимый маршрут: **обучение интерфейса записи/чтения на размеченной синтетике →
проверка автоматического поиска на ней → проверка переноса на EverMemBench**.
Это не обучение универсальной памяти на EverMemBench. Его текущий импорт содержит
один просмотренный проект только в `validation`; `train` и `test` пусты.
Непосредственное обучение на нём сейчас не готово: нужны отдельные обучающие
истории и аннотации записи, полученные без доступа к будущим вопросам/ответам.
Не передавайте `evermem-topic01-v1` в команду `train`.

Обучаются writer-only LoRA, memory tokens и projector поверх замороженной
Qwen3-1.7B. Извлечение сущностей/отношений и планирование поиска выполняет
замороженная модель по инструкциям — эти компоненты данный trainer не обучает.
Синтетический `graph_data.py` содержит группы, смену состава и свойств, цепочки
связей, неизвестные сведения. Это проверка механизма; разнообразие текстов и
повторов ограничено. Сжатие повторяющихся знаний и превосходство над RAG ещё
предстоит проверить на целевом потоке, а не объявлять по результату синтетики.

## 1. Перенос проекта и окружение

На GPU-машине нужны актуальные файлы `experiments/semantic-memory-search/`,
`experiments/issue-22-record-fidelity/record_model.py`, пакет `src/` и
`pyproject.toml`. Новые файлы могут быть ещё не закоммичены: один `git pull`
не переносит untracked-файлы. Перенесите их вместе с этой веткой.
Исходные EverMemBench JSON можно перенести или скачать в разделе 7.
`.venv` между машинами не копировать.

Если `.venv` ещё нет:

```bash
python3 -m venv .venv
```

В окружении нужен PyTorch с CUDA, совместимой с драйвером машины. Используйте
уже рабочую CUDA-сборку. Установка проекта и настройка текущего терминала:

```bash
.venv/bin/python -m pip install -e '.[dev]'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
set -o pipefail

nvidia-smi
.venv/bin/python - <<'PY'
import torch, transformers
print('torch:', torch.__version__, 'transformers:', transformers.__version__)
assert torch.cuda.is_available(), 'CUDA недоступна'
assert torch.cuda.is_bf16_supported(), 'Нужна поддержка bf16'
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM GiB:', torch.cuda.get_device_properties(0).total_memory / 2**30)
PY
```

Имя переменной именно **`CUDA_VISIBLE_DEVICES`**, с `S` на конце. Для физического
GPU 1 задайте `CUDA_VISIBLE_DEVICES=1`; в командах ниже остаётся `--device cuda`:
выбранный GPU внутри процесса становится устройством 0. Trainer однопроцессный,
DDP и распределения модели на несколько GPU в нём нет.

Скачать фиксированную ревизию модели заранее, при наличии сети:

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-1.7B',
                  revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')
PY
```

По умолчанию runner читает модель только из локального HF cache. Для офлайн-машины
перенесите полный кеш этой ревизии в используемый Hugging Face cache.
Проверка кода без обучения:

```bash
.venv/bin/python -m pytest \
  experiments/semantic-memory-search/test_pilot.py \
  experiments/semantic-memory-search/test_search.py \
  experiments/semantic-memory-search/test_evermem.py -q
```

## 2. Каталог запуска и provenance

В новом терминале повторите exports раздела 1 и задайте эти переменные.
Для каждого нового опыта выбирайте новый `MEM_RUN`. Подкаталоги результатов
создают сами скрипты; заранее создавать `train`, `smoke-train`, `validation`
или `test` нельзя: они открываются с `exist_ok=False`.

```bash
export MEM_RUN=runs/semantic-memory-search/gpu-graph-seed42-v1
export MEM_DATA="$MEM_RUN/graph-data"
export MEM_EVER="$MEM_RUN/evermem-data"
mkdir -p runs/semantic-memory-search
mkdir "$MEM_RUN"
git rev-parse HEAD > "$MEM_RUN/commit.txt"
git status --short > "$MEM_RUN/git-status.txt"
git diff --binary > "$MEM_RUN/working-tree.patch"
.venv/bin/python -m pip freeze > "$MEM_RUN/environment.txt"
cp experiments/semantic-memory-search/RUNBOOK.md "$MEM_RUN/RUNBOOK.md"

# git diff не включает untracked-файлы; сохраняем исполняемый код отдельно.
tar --exclude='__pycache__' --exclude='.pytest_cache' -czf "$MEM_RUN/code.tar.gz" \
  experiments/semantic-memory-search \
  experiments/issue-22-record-fidelity/record_model.py src pyproject.toml
```

Не продолжайте с уже существующим `MEM_RUN`: выберите другое имя. Длинные
запуски удобно выполнять в tmux. `pipefail` нужен, чтобы ошибка Python не
скрывалась успешным завершением `tee`.

## 3. Синтетические данные для обучения интерфейса

```bash
.venv/bin/python experiments/semantic-memory-search/graph_data.py \
  --output "$MEM_DATA" --train 100 --validation 20 --test 40 --seed 42

.venv/bin/python - <<'PY'
import hashlib, json, os
from pathlib import Path
root = Path(os.environ['MEM_DATA'])
manifest = json.loads((root / 'manifest.json').read_text())
families = {}
for split in ('train', 'validation', 'test'):
    path = root / f'{split}.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['files'][split]['sha256']
    with path.open() as stream:
        worlds = [json.loads(line) for line in stream if line.strip()]
    assert worlds and all(w.get('has_annotations') for w in worlds)
    families[split] = {w['family'] for w in worlds}
    assert all(0 < q['prefix'] <= len(w['episodes']) for w in worlds for q in w['queries'])
    print(split, 'worlds:', len(worlds), 'questions:', sum(len(w['queries']) for w in worlds))
assert not (families['train'] & families['validation'] or
            families['train'] & families['test'] or
            families['validation'] & families['test'])
PY
```

Каждое семейство имеет два контрфактических варианта. Они остаются в одном split.
Train содержит группы 2/3/5 участников, validation — 4/6, test — 8/12;
названия отношений также различаются между split. Писатель не получает вопрос.
Во время обучения правильные адреса используются для выбора записей, во время
основной оценки адреса выбирает модель. Это различие фиксировано протоколом.

## 4. Пробный GPU-запуск

Это две итерации обучения настоящей Qwen, проверяющие запуск; они не заменяют
основное обучение. `--tiny` здесь не используется.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEM_DATA" --output "$MEM_RUN/smoke-train" \
  --device cuda --seed 42 --memory-tokens 1 --rank 8 \
  --steps 2 --lr 2e-4 --decode-weight 1 --val-every 1 --val-questions 2 \
  2>&1 | tee "$MEM_RUN/smoke-train.log"

.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEM_DATA" --checkpoint "$MEM_RUN/smoke-train/best.pt" \
  --output "$MEM_RUN/smoke-eval" --device cuda --split validation --max-worlds 2 \
  --variants combined,semantic,symbolic,rag,rag_iterative,oracle,null,shuffled \
  --search-mode iterative --search-steps 6 --read-batch-size 4 \
  --budget-bytes 65536 --semantic-fraction 0.75 --read-tokens 256 --top-k 4 \
  --parser-context-tokens 256 --parser-max-new-tokens 512 --max-new-tokens 256 \
  2>&1 | tee "$MEM_RUN/smoke-eval.log"
```

Проверить `smoke-train/best.pt`, `checkpoint.json`, конечный `smoke-eval/summary.json`,
отсутствие NaN/OOM. В `writes.jsonl` и `predictions.jsonl` посмотреть ошибки JSON
и неполный поиск: успешное завершение процесса ещё не означает успешную память.
Лучшим может оказаться шаг 0 — это допустимо, но не свидетельствует об обучении.

## 5. Основное обучение с нуля

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py train \
  --data "$MEM_DATA" --output "$MEM_RUN/train" \
  --device cuda --seed 42 --memory-tokens 1 --rank 8 \
  --steps 2000 --lr 2e-4 --decode-weight 1 --val-every 100 --val-questions 32 \
  2>&1 | tee "$MEM_RUN/train.log"
```

Один шаг — один вопрос, batch-size и gradient accumulation в этом trainer нет.
Loss = QA CE + CE чтения полного значения записи, включая условия и списки.
Оптимизатор AdamW, clipping 1; scheduler/warm-up не реализованы. Лучший checkpoint
выбирается по сумме этих loss на фиксированной validation-подвыборке, включая
шаг 0. При каждом улучшении сохраняется `train/best.pt`.

Итоговые файлы: `best.pt`, `checkpoint.json`, `train.jsonl`, `run.json`.
`run.json` содержит модель/revision, prompt, hashes данных/кода, seed и число
обучаемых параметров. 2000 шагов — пилотный бюджет, не утверждение о сходимости.

**Resume нет:** optimizer/RNG не сохраняются; `--checkpoint` используется только
при evaluate. Его передача в train не возобновляет обучение. После прерывания
сохранившийся `best.pt` можно оценить, но завершение 2000 шагов нужно проверять
по `train.jsonl`. При OOM сохранить лог, выбрать новый каталог и явно зафиксировать
изменение конфигурации. Проверенной оценки требуемой VRAM пока нет.

## 6. Сравнение на синтетической validation

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEM_DATA" --checkpoint "$MEM_RUN/train/best.pt" \
  --output "$MEM_RUN/validation" --device cuda --split validation \
  --variants combined,semantic,symbolic,rag,rag_iterative,oracle,null,shuffled \
  --search-mode iterative --search-steps 6 --read-batch-size 4 \
  --budget-bytes 65536 --semantic-fraction 0.75 --read-tokens 256 --top-k 4 \
  --parser-context-tokens 256 --parser-max-new-tokens 512 --max-new-tokens 256 \
  2>&1 | tee "$MEM_RUN/validation.log"

.venv/bin/python experiments/semantic-memory-search/compare.py \
  "$MEM_RUN/validation/predictions.jsonl" --candidate combined \
  > "$MEM_RUN/validation/paired-vs-rag.json"
```

`compare.py` сравнивает совместную правильность изменённого и нетронутого фактов
с однократным `rag`. Он не вычисляет сравнение с `rag_iterative`; его результаты
смотрите отдельно в `summary.json`. Oracle — диагностика с правильными адресами,
а не основной результат. `shuffled` сравнивайте с `semantic`, поскольку в нём
отключён эпизодический буфер. У RAG нет обученного адаптера: ресурсы обучения
систем различаются, даже при равных лимитах хранения и чтения.

Для групп один пакет из четырёх записей не является ограничением числа людей:
поиск может делать несколько чтений. Но все промежуточные чтения вместе с
ответом должны уложиться в 256 токенов. Неполные списки и нехватку бюджета
учитывать как ограничения этого запуска, а не скрывать.

До test выберите и зафиксируйте настройки на validation. Если выполняете sweep
из PROTOCOL.md (16/64/256 КиБ и доли 0.25/0.5/0.75), каждому варианту нужен свой
output. Следующая команда test использует исходные 64 КиБ/0.75/256; при другом
выборе замените соответствующие аргументы и сохраните выбор в журнале.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEM_DATA" --checkpoint "$MEM_RUN/train/best.pt" \
  --output "$MEM_RUN/test" --device cuda --split test \
  --variants combined,semantic,symbolic,rag,rag_iterative,oracle,null,shuffled \
  --search-mode iterative --search-steps 6 --read-batch-size 4 \
  --budget-bytes 65536 --semantic-fraction 0.75 --read-tokens 256 --top-k 4 \
  --parser-context-tokens 256 --parser-max-new-tokens 512 --max-new-tokens 256 \
  2>&1 | tee "$MEM_RUN/test.log"

.venv/bin/python experiments/semantic-memory-search/compare.py \
  "$MEM_RUN/test/predictions.jsonl" --candidate combined \
  > "$MEM_RUN/test/paired-vs-rag.json"
```

Для вывода по протоколу повторить обучение с seeds 43 и 44 в новых каталогах,
сохраняя тот же готовый `MEM_DATA` и выбранную политику бюджетов. Один seed — пилот.
Не перегенерировать test и не выбирать параметры по его результату.

## 7. EverMemBench: подготовка полного потока

Перенести два ранее проверенных исходных файла в
`runs/semantic-memory-search/evermem-audit/`. Если их нет, скачать:

```bash
mkdir -p runs/semantic-memory-search/evermem-audit
curl -L --fail \
  https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic/resolve/main/01/dialogue.json \
  -o runs/semantic-memory-search/evermem-audit/evermem-dialogue.json
curl -L --fail \
  https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic/resolve/main/01/qa_01.json \
  -o runs/semantic-memory-search/evermem-audit/evermem-qa_01.json

.venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
root = Path('runs/semantic-memory-search/evermem-audit')
expected = {
    'evermem-dialogue.json': '16e4fc66c47eb742cc75097ab5ea6d95e1fae8963841391e58a8e4ec35ace2dc',
    'evermem-qa_01.json': '358e22d138e24c5e655fc2c09e7f63e22e25603a065d65c946ab30ed57884d3c',
}
for name, digest in expected.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
print('Source hashes OK')
PY

.venv/bin/python experiments/semantic-memory-search/evermem_data.py \
  --dialogue runs/semantic-memory-search/evermem-audit/evermem-dialogue.json \
  --qa runs/semantic-memory-search/evermem-audit/evermem-qa_01.json \
  --output "$MEM_EVER"
```

URL `main` может измениться: при несовпадении hashes не продолжайте как будто
это прежний корпус. Используйте сохранённые файлы или зафиксируйте новую версию
как отдельную ревизию данных. Ожидается 10 222 сообщения и 488 вопросов.
Писатель получает только хронологический поток текста с автором/группой/временем.
Профили, вопросы, ответы и gold-ссылки не используются для записи. Вопросы задаются
после полной истории. Разбивать вопросы одной истории между train/test нельзя.

## 8. Перенос обученного интерфейса на EverMemBench

Это исследовательская оценка переноса **с синтетики**, не итог основного опыта
обучения на EverMemBench. `--max-worlds 1` здесь не ускоряет существенно: один мир
содержит все 10 222 сообщения. Короткого GPU smoke на этом импорте пока нет.
Начните с проверки запуска на синтетике из раздела 4.

```bash
.venv/bin/python -u experiments/semantic-memory-search/run.py evaluate \
  --data "$MEM_EVER" --checkpoint "$MEM_RUN/train/best.pt" \
  --output "$MEM_RUN/evermem-transfer" --device cuda --split validation \
  --variants combined,semantic,symbolic,rag,rag_iterative,null,shuffled \
  --search-mode iterative --search-steps 6 --read-batch-size 4 \
  --budget-bytes 65536 --semantic-fraction 0.75 --read-tokens 256 --top-k 4 \
  --parser-context-tokens 256 --parser-max-new-tokens 512 --max-new-tokens 256 \
  2>&1 | tee "$MEM_RUN/evermem-transfer.log"
```

`oracle` исключён: в этом корпусе нет аннотаций операций записи/адресов.
Каждый автоматический вариант снова обрабатывает весь поток; кеша общей записи
и resume оценки нет. Планируйте длительный запуск. `symbolic` хранит текстовые
значения и помогает отделить ошибки извлечения/поиска от ошибок векторного чтения.

Не применять старый `compare.py` к этому результату: парных групп вопросов из
синтетического протокола здесь нет. В `summary.json` — строгий EM и диагностические
метрики, в `predictions.jsonl` — все ответы. Для MCQ верный ответ — только буква;
для открытого ответа EM не учитывает перефразирование. Поэтому общий EM не заменяет
содержательную оценку открытых ответов. Размеченные источники включают контекст,
и их покрытие тоже не равно правильности ответа.

## 9. Что вернуть после запуска

Сохранить `train.log`, `train/{best.pt,checkpoint.json,train.jsonl,run.json}`,
каталоги оценки с `summary.json`, `predictions.jsonl`, `writes.jsonl`, `run.json`,
manifests обоих наборов, `environment.txt`, `code.tar.gz` и копию этого runbook.
Ошибки извлечения/поиска и неудачные попытки сохранять вместе с успешными.

Для завершения целевого опыта на EverMemBench всё ещё нужны: независимое
разбиение обучающих историй, вопросонезависимая разметка записи для trainer,
оценка качества этой разметки, метрики обновления и сжатия, а также согласованное
сравнение ответов. Данный runbook не объявляет эти недостающие этапы выполненными.
