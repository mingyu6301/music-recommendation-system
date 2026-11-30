"""Versioned Last.fm integration; importing this module never writes or calls an API."""
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

FIELDS = ('lyrics', 'comments', 'track_tags', 'artist_tags', 'wiki')
WEIGHTS = {'lyrics': .4, 'comments': .4, 'track_tags': .08, 'artist_tags': .02, 'wiki': .1}
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)*", re.I)

def clean_text(value):
    if not isinstance(value, str):
        return ''
    value = html.unescape(value)
    value = re.sub(r'<(?:script|style)\b[^>]*>.*?</(?:script|style)>', ' ', value, flags=re.I | re.S)
    value = re.sub(r'<[^>]*>', ' ', value)
    value = re.sub(r'Read more on Last\.fm\.?', ' ', value, flags=re.I)
    value = re.sub(r'User-contributed text is available under the Creative Commons By-SA License; additional terms may apply\.?', ' ', value, flags=re.I)
    return re.sub(r'\s+', ' ', value).strip()

def tokenize(value):
    return TOKEN_PATTERN.findall(clean_text(value).lower())

def tags(value, limit=10):
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if isinstance(item, dict):
            item = item.get('name', '')
        item = clean_text(item).lower()
        if item and item not in result:
            result.append(item)
    return result[:limit]

def read_jsonl(file):
    with Path(file).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def write_json(file, data):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_name(file.name + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(file)

def digest(file):
    h = hashlib.sha256()
    with Path(file).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def load_lastfm(file):
    records, rows, invalid = {}, 0, 0
    with Path(file).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
                key = str(row['music4all_id'])
            except (ValueError, KeyError, TypeError):
                invalid += 1
                continue
            # Same selection policy as existing final_merge.py: latest success wins.
            if key not in records or row.get('status') == 'success':
                records[key] = row
    report = {'raw_rows': rows, 'invalid_rows': invalid, 'unique_songs': len(records),
              'duplicate_rows': rows - invalid - len(records),
              'status_counts': dict(Counter(r.get('status', 'unknown') for r in records.values()))}
    for key in ('track_tags', 'artist_tags', 'wiki'):
        report[key + '_raw_songs'] = sum(bool(r.get(key)) for r in records.values())
    return records, report

def sequences(song, metadata):
    return {
        'lyrics': [tokenize(song.get('lyrics', ''))],
        'comments': [tokenize(c) for c in song.get('comments', [])],
        'track_tags': [tokenize(' '.join(tags(metadata.get('track_tags'))))],
        'artist_tags': [tokenize(' '.join(tags(metadata.get('artist_tags'))))],
        'wiki': [tokenize(metadata.get('wiki', ''))],
    }

def prepare(source, output, min_count=10):
    source, output = Path(source), Path(output)
    if min_count < 1:
        raise ValueError('min_count must be >= 1')
    if (output / 'manifest.json').exists():
        raise FileExistsError('이 출력 폴더는 이미 준비되었습니다. 새 출력 폴더를 지정하세요.')
    source = Path(source)

    if source.is_file():
        source_file = source
    else:
        source_file = source / "cleaned_dataset_v6_2.json"
    songs = json.loads(source_file.read_text(encoding='utf-8'))
    by_id = {str(s['music4all_id']): s for s in songs}
    if len(by_id) != len(songs):
        raise ValueError('Source has duplicate song IDs')
    splits, seen = {}, set()
    for split in ('train', 'valid', 'test'):
        ids = [str(s['music4all_id']) for s in read_jsonl(source / 'model_data_v6' / (split + '.jsonl'))]
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError('Split overlap or duplicate song ID')
        seen.update(ids)
        splits[split] = sorted(ids)
    if seen != set(by_id):
        raise ValueError('Source IDs do not match existing splits')
    # The supplied final dataset already contains Last.fm fields in each song.
    metadata = by_id
    collected = {'source': 'embedded_in_final_dataset', 'unique_songs': len(by_id)}
    counts = Counter()
    for key in splits['train']:
        for docs in sequences(by_id[key], metadata.get(key, {})).values():
            for words in docs:
                counts.update(words)
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for word in sorted((w for w, n in counts.items() if n >= min_count), key=lambda w: (-counts[w], w)):
        vocab[word] = len(vocab)
    if len(vocab) < 3:
        raise ValueError('No usable training vocabulary')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'word_to_id.json', vocab)
    coverage, split_sizes = {}, {}
    catalog = []
    for split, ids in splits.items():
        statistics = {f: {'songs_with_text': 0, 'songs_with_known_tokens': 0, 'tokens': 0, 'unknown_tokens': 0} for f in FIELDS}
        with (output / (split + '.jsonl')).open('w', encoding='utf-8') as stream:
            for key in ids:
                seqs = sequences(by_id[key], metadata.get(key, {}))
                record = {'music4all_id': key, 'fields': {}}
                for field, docs in seqs.items():
                    encoded = [[vocab.get(word, 1) for word in words] for words in docs if words]
                    record['fields'][field] = encoded
                    stats = statistics[field]
                    stats['songs_with_text'] += bool(encoded)
                    stats['songs_with_known_tokens'] += any(i > 1 for doc in encoded for i in doc)
                    stats['tokens'] += sum(map(len, encoded))
                    stats['unknown_tokens'] += sum(i == 1 for doc in encoded for i in doc)
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                s = by_id[key]
                catalog.append({'music4all_id': key, 'artist': s.get('artist', ''), 'title': s.get('title', ''), 'album': s.get('album', '')})
        coverage[split], split_sizes[split] = statistics, len(ids)
    write_json(output / 'catalog.json', catalog)
    report = {'lastfm_collection': collected, 'matched_catalog_songs': len(seen & metadata.keys()),
              'source_songs': len(songs), 'split_sizes': split_sizes, 'min_count': min_count,
              'vocab_size': len(vocab), 'coverage': coverage, 'tag_limit_per_field': 10,
              'note': 'Raw collection counts are nonempty fields, not API-call counts. Artist tags are artist-level, not track-specific.'}
    write_json(output / 'collection_report.json', report)
    artifact_hashes = {name: digest(output / name) for name in ['word_to_id.json', 'catalog.json', 'train.jsonl', 'valid.jsonl', 'test.jsonl']}
    fingerprint = hashlib.sha256(json.dumps(artifact_hashes, sort_keys=True).encode()).hexdigest()
    write_json(output / 'manifest.json', {'version': 'lastfm-v7', 'fingerprint': fingerprint, 'artifact_hashes': artifact_hashes,
        'source_hashes': {'cleaned_dataset_v6_2.json': digest(source_file), 'lastfm_all.jsonl': 'embedded_in_final_dataset'},
        'fields': list(FIELDS), 'weights': WEIGHTS})
    return report

def verify_data(output, inference_only=False):
    output = Path(output)
    manifest = json.loads((output / 'manifest.json').read_text())
    if manifest['version'] != 'lastfm-v7':
        raise ValueError('Expected v7 dataset')
    hashes = manifest['artifact_hashes']
    if inference_only:
        hashes = {name: hashes[name] for name in ('word_to_id.json', 'catalog.json')}
    for name, expected in hashes.items():
        if digest(output / name) != expected:
            raise ValueError('Dataset changed after preparation: ' + name)
    return manifest
