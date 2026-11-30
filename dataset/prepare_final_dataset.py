"""Convert final_dataset.json (one comment per row) to v7 song-level inputs.
Requires: pip install ijson
Run: python prepare_final_dataset.py --input final_dataset.json --output .
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import ijson


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('final_dataset.json'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    dbpath = out / '_conversion_work.sqlite3'
    if dbpath.exists():
        raise FileExistsError(f'{dbpath} exists; remove it only if an earlier conversion is no longer needed')
    con = sqlite3.connect(dbpath)
    con.execute('CREATE TABLE songs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
    con.execute('CREATE TABLE comments (id TEXT NOT NULL, comment TEXT NOT NULL)')
    con.execute('CREATE INDEX comments_id ON comments(id)')
    rows = 0
    with args.input.open('rb') as f:
        for item in ijson.items(f, 'item'):
            if not isinstance(item, dict) or not item.get('music4all_id'):
                continue
            sid = str(item['music4all_id'])
            payload = {k: item.get(k, [] if k.endswith('_tags') else '') for k in
                       ('music4all_id', 'artist', 'title', 'album', 'lyrics', 'track_tags', 'artist_tags', 'wiki')}
            con.execute('INSERT OR IGNORE INTO songs VALUES (?,?)', (sid, json.dumps(payload, ensure_ascii=False)))
            comment = item.get('comment')
            if isinstance(comment, str) and comment.strip():
                con.execute('INSERT INTO comments VALUES (?,?)', (sid, comment.strip()))
            rows += 1
            if rows % 10000 == 0:
                con.commit()
                print('Read rows:', rows, flush=True)
    con.commit()
    splits = out / 'model_data_v6'
    splits.mkdir(exist_ok=True)
    streams = {s: (splits / f'{s}.jsonl').open('w', encoding='utf-8') for s in ('train', 'valid', 'test')}
    song_count = 0
    with (out / 'cleaned_dataset_v6_2.json').open('w', encoding='utf-8') as dest:
        dest.write('[\n')
        for sid, raw in con.execute('SELECT id, payload FROM songs ORDER BY id'):
            song = json.loads(raw)
            song['comments'] = [c for (c,) in con.execute('SELECT comment FROM comments WHERE id=?', (sid,))]
            if song_count:
                dest.write(',\n')
            json.dump(song, dest, ensure_ascii=False)
            bucket = int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16) % 100
            split = 'train' if bucket < 80 else 'valid' if bucket < 90 else 'test'
            streams[split].write(json.dumps({'music4all_id': sid}, ensure_ascii=False) + '\n')
            song_count += 1
        dest.write('\n]\n')
    for stream in streams.values():
        stream.close()
    con.close()
    print(f'Converted {rows} rows into {song_count} unique songs')
    print(f'Outputs: {out / "cleaned_dataset_v6_2.json"} and {splits}')
    print(f'Intermediate database: {dbpath} (may be deleted after checking outputs)')

if __name__ == '__main__':
    main()
