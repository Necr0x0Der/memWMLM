"""Prepare article-disjoint SQuAD 1.1 memory groups."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def groups(articles, size, split):
    result = []
    for article in articles:
        paragraphs = article['paragraphs']
        for start in range(0, len(paragraphs), size):
            selected = paragraphs[start:start + size]
            records = [p['context'] for p in selected]
            questions = []
            for index, paragraph in enumerate(selected):
                for qa in paragraph['qas']:
                    answers = qa['answers']
                    if not answers:
                        raise ValueError('SQuAD 1.1 requires answerable questions')
                    for answer in answers:
                        offset = answer['answer_start']
                        if paragraph['context'][offset:offset + len(answer['text'])] != answer['text']:
                            raise ValueError(f"Invalid answer span: {qa['id']}")
                    questions.append(dict(id=qa['id'], question=qa['question'], paragraph=index,
                                          answers=list(dict.fromkeys(a['text'] for a in answers))))
            if questions:
                result.append(dict(id=f"{split}:{article['title']}:{start}", title=article['title'],
                                   paragraphs=records, questions=questions))
    return result


def prepare(train_path, dev_path, output, size=8, seed=42, validation_fraction=.1):
    if output.exists():
        raise FileExistsError(output)
    if size < 2 or not 0 < validation_fraction < 1:
        raise ValueError('group size >= 2 and validation fraction in (0,1) required')
    train = json.loads(train_path.read_text())['data']
    test = json.loads(dev_path.read_text())['data']
    titles = [a['title'] for a in train]
    if len(set(titles)) != len(titles) or set(titles) & {a['title'] for a in test}:
        raise ValueError('Duplicate or overlapping article titles')
    random.Random(seed).shuffle(train)
    count = max(1, round(len(train) * validation_fraction))
    if count >= len(train):
        raise ValueError('Need articles for both train and validation')
    splits = dict(train=train[count:], validation=train[:count], test=test)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '-', dir=output.parent))
    try:
        manifest = dict(format_version=1, seed=seed, paragraphs_per_group=size,
                        sources={'train': digest(train_path), 'official_dev': digest(dev_path)}, outputs={})
        for split, articles in splits.items():
            data = groups(articles, size, split)
            if not data:
                raise ValueError(f'Empty split {split}')
            path = temporary / f'{split}.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in data))
            manifest['outputs'][split] = dict(sha256=digest(path), groups=len(data),
                questions=sum(len(row['questions']) for row in data), articles=[a['title'] for a in articles])
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    print(json.dumps(manifest, indent=2))


def read_split(directory, split):
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / f'{split}.jsonl'
    if digest(path) != manifest['outputs'][split]['sha256']:
        raise ValueError(f'Dataset hash mismatch: {split}')
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--paragraphs-per-group', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    prepare(args.train, args.dev, args.output, args.paragraphs_per_group, args.seed)
