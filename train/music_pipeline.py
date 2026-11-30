"""Word2Vec -> shared BiGRU/Attention -> field-weighted song vector -> cosine Top-K."""
import argparse
import json
import random
from pathlib import Path

from dataset.music_data import FIELDS, WEIGHTS, digest, prepare, read_jsonl, tokenize, verify_data, write_json


def torch_setup(device='auto'):
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch, torch.device(device)


def train_word2vec(output, epochs=5, min_count=10):
    import numpy as np
    from gensim.models import Word2Vec
    torch, _ = torch_setup('cpu')
    output = Path(output)
    manifest = verify_data(output)
    if (output / 'word2vec.manifest.json').exists():
        raise FileExistsError('Word2Vec already exists. Use a new output folder for a new run.')
    vocab = json.loads((output / 'word_to_id.json').read_text())
    reverse = {i: word for word, i in vocab.items()}

    class Corpus:
        def __iter__(self):
            for row in read_jsonl(output / 'train.jsonl'):
                for docs in row['fields'].values():
                    for ids in docs:
                        words = [reverse[i] for i in ids if i > 1]
                        # Single-token genre/tag fields still contribute their vocabulary.
                        if words:
                            yield words

    model = Word2Vec(vector_size=100, window=5, min_count=1, sg=1, negative=5, workers=2, seed=42)
    corpus = Corpus()
    model.build_vocab(corpus)
    model.train(corpus, total_examples=model.corpus_count, epochs=epochs)
    model.save(str(output / 'word2vec.model'))
    matrix = np.zeros((len(vocab), 100), dtype=np.float32)
    for word, index in vocab.items():
        if index > 1 and word in model.wv:
            matrix[index] = model.wv[word]
    matrix[1] = np.random.default_rng(42).normal(0, .01, 100)
    torch.save(torch.from_numpy(matrix), output / 'embeddings.pt')
    write_json(output / 'word2vec.manifest.json', {'fingerprint': manifest['fingerprint'], 'epochs': epochs,
        'embedding_sha256': digest(output / 'embeddings.pt'), 'word2vec_sha256': digest(output / 'word2vec.model')})
    print('Word2Vec: all five fields included; embeddings saved.', flush=True)


def document(ids, torch):
    result = torch.zeros((8, 64), dtype=torch.long)
    values = ids[:512]
    if values:
        result.view(-1)[:len(values)] = torch.tensor(values, dtype=torch.long)
    return result


def usable_fields(row):
    # All-UNK documents cannot carry reliable semantics; missing metadata is optional.
    return {f: [ids for ids in row['fields'].get(f, []) if any(i > 1 for i in ids[:512])] for f in FIELDS}


def choose_pair(row, epoch, index):
    """Deterministic, lyric-first positive pairs; weighted field sampling.

    Validation uses fixed epoch=0. Repeated examples are possible, so this is
    an ablation experiment, not a guarantee of improved retrieval accuracy.
    """
    fields = {f: docs for f, docs in usable_fields(row).items() if docs}
    if len(fields) < 2:
        return None
    anchor = 'lyrics' if 'lyrics' in fields else next(iter(fields))
    targets = [f for f in fields if f != anchor]
    field_priority = {'comments': 12, 'wiki': 5, 'track_tags': 2, 'artist_tags': 1}
    choices = [f for f in targets for _ in range(field_priority.get(f, 1))]
    rng = random.Random(42 + epoch * 1000003 + index * 1009)
    target = choices[rng.randrange(len(choices))]
    left = fields[anchor][rng.randrange(len(fields[anchor]))]
    right = fields[target][rng.randrange(len(fields[target]))]
    return left, right, target


def checked_embeddings(output, manifest, torch):
    info = json.loads((output / 'word2vec.manifest.json').read_text())
    if info['fingerprint'] != manifest['fingerprint'] or info['embedding_sha256'] != digest(output / 'embeddings.pt'):
        raise ValueError('Word2Vec/dataset mismatch; rebuild v7 Word2Vec first')
    return torch.load(output / 'embeddings.pt', map_location='cpu', weights_only=True)


def train_han(output, epochs=10, batch_size=16, device='auto', lr=1e-4, trainable_embedding=False):
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from model.han_model import HANEncoder
    torch, device = torch_setup(device)
    output = Path(output)
    manifest = verify_data(output)
    if (output / 'han.pt').exists():
        raise FileExistsError('HAN checkpoint already exists; preserve it and use a new run directory.')
    matrix = checked_embeddings(output, manifest, torch)
    model = HANEncoder(matrix, trainable_embedding=trainable_embedding).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=.01)
    rows = {split: [r for r in read_jsonl(output / (split + '.jsonl')) if choose_pair(r, 0, 0)] for split in ('train', 'valid')}
    if any(len(r) < 2 for r in rows.values()):
        raise ValueError('Need at least two songs with two usable fields in both train and valid')
    history, best = [], float('inf')

    def epoch_pass(split, epoch):
        training = split == 'train'
        model.train(training)
        samples = rows[split]
        class Pairs:
            def __len__(self): return len(samples)
            def __getitem__(self, i):
                a, b, field = choose_pair(samples[i], epoch if training else 0, i)
                return document(a, torch), document(b, torch), field
        loader = DataLoader(Pairs(), batch_size=batch_size, shuffle=training, num_workers=0)
        total, count, targets = 0., 0, {}
        for left, right, fields in loader:
            if len(left) < 2:
                continue
            with torch.set_grad_enabled(training):
                a = F.normalize(model(left.to(device))[0], dim=1)
                b = F.normalize(model(right.to(device))[0], dim=1)
                logits = a @ b.T / .07
                labels = torch.arange(len(a), device=device)
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss')
                if training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
            total += loss.item() * len(left)
            count += len(left)
            for f in fields: targets[f] = targets.get(f, 0) + 1
        return total / count, targets

    for epoch in range(epochs):
        train_loss, targets = epoch_pass('train', epoch)
        valid_loss, _ = epoch_pass('valid', epoch)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss, 'valid_loss': valid_loss, 'positive_target_counts': targets})
        print(history[-1], flush=True)
        if valid_loss < best:
            best = valid_loss
            torch.save({'model_state_dict': model.state_dict(), 'fingerprint': manifest['fingerprint'],
                'embedding_sha256': digest(output / 'embeddings.pt'), 'epoch': epoch + 1, 'valid_loss': best,
                'fields': list(FIELDS), 'trainable_embedding': trainable_embedding}, output / 'han.pt')
        write_json(output / 'training_report.json', {'history': history, 'best_valid_loss': best,
            'training': 'weighted same-song different-field contrastive learning; not human query labels', 'lr': lr, 'trainable_embedding': trainable_embedding, 'batch_size': batch_size})


def load_han(output, device, inference_only=False):
    from model.han_model import HANEncoder
    torch, device = torch_setup(device)
    output = Path(output)
    manifest = verify_data(output, inference_only=inference_only)
    matrix = checked_embeddings(output, manifest, torch)
    checkpoint = torch.load(output / 'han.pt', map_location='cpu', weights_only=True)
    if checkpoint['fingerprint'] != manifest['fingerprint'] or checkpoint['embedding_sha256'] != digest(output / 'embeddings.pt'):
        raise ValueError('HAN/dataset mismatch; do not mix v6 and v7 artifacts')
    model = HANEncoder(matrix, trainable_embedding=checkpoint.get('trainable_embedding', False)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return torch, device, model, manifest


def field_vectors(row, model, device, torch):
    import torch.nn.functional as F
    fields = usable_fields(row)
    groups, documents = [], []
    for f, docs in fields.items():
        if f == 'comments' and len(docs) > 8:
            docs = [docs[i * len(docs) // 8] for i in range(8)]
        for ids in docs:
            groups.append(f)
            documents.append(document(ids, torch))
    if not documents:
        return {}
    with torch.inference_mode():
        encoded = F.normalize(model(torch.stack(documents).to(device))[0], dim=1)
    result = {}
    for f in FIELDS:
        indexes = [i for i, group in enumerate(groups) if group == f]
        if indexes:
            vector = F.normalize(encoded[indexes].mean(dim=0), dim=0)
            if torch.isfinite(vector).all() and vector.norm() > 0:
                result[f] = vector
    return result


def combine(vectors, weights, torch):
    import torch.nn.functional as F
    available = {f: v for f, v in vectors.items() if weights.get(f, 0) > 0}
    if not available:
        return None
    total = sum(weights[f] for f in available)
    return F.normalize(sum(weights[f] * v for f, v in available.items()) / total, dim=0)


def embed(output, device='auto'):
    output = Path(output)
    torch, device, model, manifest = load_han(output, device)
    ids, combined, baseline, available = [], [], [], []
    for split in ('train', 'valid', 'test'):
        for row in read_jsonl(output / (split + '.jsonl')):
            vectors = field_vectors(row, model, device, torch)
            full = combine(vectors, WEIGHTS, torch)
            old = combine(vectors, {'lyrics': .5, 'comments': .5}, torch)
            if full is None or not torch.isfinite(full).all() or full.norm() <= 0:
                continue
            ids.append(row['music4all_id']); combined.append(full.cpu())
            baseline.append(old.cpu() if old is not None else torch.zeros_like(full).cpu())
            available.append(list(vectors))
            if len(ids) % 500 == 0: print('Encoded songs:', len(ids), flush=True)
    if not ids: raise ValueError('No song vectors were generated')
    torch.save({'music_ids': ids, 'embeddings': torch.stack(combined), 'lyrics_comments': torch.stack(baseline),
        'available_fields': available, 'weights': WEIGHTS, 'fingerprint': manifest['fingerprint'],
        'checkpoint_sha256': digest(output / 'han.pt')}, output / 'song_vectors.pt')
    write_json(output / 'vector_report.json', {'songs': len(ids), 'dimension': combined[0].numel(), 'weights': WEIGHTS,
        'with_field': {f: sum(f in fields for fields in available) for f in FIELDS},
        'note': 'lyrics_comments is an ablation of the SAME v7-trained encoder, not the old v6 model.'})
    print('Song vectors saved:', len(ids), flush=True)


def search(output, query, top_k=10, device='auto', allow_model_download=False):
    import torch.nn.functional as F
    import re
    output = Path(output)
    torch, device, model, manifest = load_han(output, device, inference_only=True)
    original = query
    if re.search('[가-힣]', query):
        from transformers import MarianMTModel, MarianTokenizer
        name = 'Helsinki-NLP/opus-mt-ko-en'
        try:
            tokenizer = MarianTokenizer.from_pretrained(name, local_files_only=not allow_model_download)
            translator = MarianMTModel.from_pretrained(name, local_files_only=not allow_model_download).eval()
        except OSError as exc:
            raise RuntimeError('번역 모델 캐시가 없습니다. 영어 질문을 사용하거나 --allow-model-download로 명시적으로 다운로드하세요.') from exc
        with torch.inference_mode():
            values = translator.generate(**tokenizer(query, return_tensors='pt', truncation=True, max_length=256), max_new_tokens=128, num_beams=4)
        query = tokenizer.decode(values[0], skip_special_tokens=True)
    vocab = json.loads((output / 'word_to_id.json').read_text())
    words = tokenize(query)
    token_ids = [vocab.get(w, 1) for w in words]
    if not any(i > 1 for i in token_ids[:512]):
        raise ValueError('질문에 학습 어휘가 없습니다. 다른 표현을 사용해 주세요.')
    saved = torch.load(output / 'song_vectors.pt', map_location='cpu', weights_only=True)
    if saved['fingerprint'] != manifest['fingerprint'] or saved['checkpoint_sha256'] != digest(output / 'han.pt'):
        raise ValueError('Song vectors are stale; run embed with the current model')
    with torch.inference_mode():
        q = F.normalize(model(document(token_ids, torch).unsqueeze(0).to(device))[0], dim=1)
        vectors = F.normalize(saved['embeddings'].to(device), dim=1)
        scores, indices = torch.topk((q @ vectors.T).squeeze(0), min(top_k, len(vectors)))
    catalog = {r['music4all_id']: r for r in json.loads((output / 'catalog.json').read_text())}
    results = []
    for index, score in zip(indices.tolist(), scores.tolist()):
        key = saved['music_ids'][index]
        results.append({**catalog[key], 'score': score, 'used_fields': saved['available_fields'][index]})
    return {'query': original, 'encoded_query': query, 'results': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'word2vec', 'train', 'embed', 'search'])
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parent.parent / 'dataset')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'model_data_final')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--min-count', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--trainable-embedding', action='store_true')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps', 'cuda'])
    parser.add_argument('--query')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--allow-model-download', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.top_k < 1:
        parser.error('epochs/top-k must be >= 1 and batch-size >= 2')
    if args.command == 'prepare':
        report = prepare(args.source, args.output, args.min_count)
        print(json.dumps(report['lastfm_collection'], ensure_ascii=False, indent=2))
    elif args.command == 'word2vec': train_word2vec(args.output, args.epochs)
    elif args.command == 'train': train_han(args.output, args.epochs, args.batch_size, args.device, args.lr, args.trainable_embedding)
    elif args.command == 'embed': embed(args.output, args.device)
    elif args.command == 'search':
        if not args.query: parser.error('--query is required')
        print(json.dumps(search(args.output, args.query, args.top_k, args.device, args.allow_model_download), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
