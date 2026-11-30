
import json
import re
import zipfile
from pathlib import Path

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
# 코사인 유사도 기반 임시 기준. 수동 레이블로 검증/보정해야 함.
THRESHOLDS = (0.24, 0.36, 0.48)


def find_dataset(dataset_dir):
    candidates = [
        dataset_dir / "final_dataset.json",
        dataset_dir / "final_dataset.zip",
        dataset_dir.parent / "final_dataset.json",
        dataset_dir.parent / "final_dataset.zip",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("dataset/final_dataset.json 또는 dataset/final_dataset.zip 파일을 찾지 못했습니다.")


def read_selected_songs(dataset_path, wanted):
    try:
        import ijson
    except ImportError as exc:
        raise RuntimeError("ijson 설치 필요: pip install ijson") from exc
    selected = {}
    if dataset_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(dataset_path) as z:
            name = next((n for n in z.namelist() if n.endswith("final_dataset.json")), None)
            if name is None:
                raise ValueError("ZIP에 final_dataset.json이 없습니다.")
            with z.open(name) as f:
                for song in ijson.items(f, "item"):
                    sid = str(song.get("music4all_id", ""))
                    if sid in wanted:
                        selected[sid] = song
                        if len(selected) == len(wanted):
                            break
    else:
        with dataset_path.open("rb") as f:
            for song in ijson.items(f, "item"):
                sid = str(song.get("music4all_id", ""))
                if sid in wanted:
                    selected[sid] = song
                    if len(selected) == len(wanted):
                        break
    return selected


def chunks(text, max_words=100, stride=75, max_chunks=12):
    if not isinstance(text, str):
        return []
    words = re.sub(r"\\s+", " ", text).strip().split()
    if len(words) < 5:
        return []
    return [" ".join(words[i:i + max_words])
            for i in range(0, len(words), stride)][:max_chunks]


def relevance_from_similarity(score):
    return sum(score >= threshold for threshold in THRESHOLDS)


def run_semantic_auto(recommendations_path, labels_path, dataset_dir,
                      read_csv, write_csv, label_fields):
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("패키지 설치 필요: pip install sentence-transformers numpy ijson") from exc

    recommendations = read_csv(recommendations_path)
    if not recommendations:
        raise ValueError("추천 결과가 없습니다. python -m evaluation.evaluate collect 먼저 실행하세요.")

    wanted = {str(r["song_id"]) for r in recommendations}
    dataset_path = find_dataset(Path(dataset_dir))
    print(f"원본 데이터 검색: {dataset_path}")
    songs = read_selected_songs(dataset_path, wanted)
    print(f"추천곡 {len(wanted)}개 중 가사/댓글 데이터 {len(songs)}개 발견")

    model = SentenceTransformer(MODEL_NAME)
    # collect()가 생성한 영어 번역 검색어를 사용하므로 영어 문장 모델을 사용함.
    queries = list(dict.fromkeys(r.get("encoded_query") or r["query"] for r in recommendations))
    q_vectors = model.encode(queries, normalize_embeddings=True, show_progress_bar=False)
    query_vectors = dict(zip(queries, q_vectors))

    # 같은 곡이 여러 검색어에서 등장하면 곡의 텍스트 임베딩을 재사용.
    song_chunks = {}
    flat_chunks = []
    for sid, song in songs.items():
        lyrics = chunks(song.get("lyrics", ""), max_chunks=12)
        comments = chunks(song.get("comment") or song.get("comments") or "", max_chunks=12)
        start = len(flat_chunks)
        flat_chunks.extend(lyrics + comments)
        song_chunks[sid] = (start, len(flat_chunks), len(lyrics))
    if not flat_chunks:
        raise ValueError("추천곡의 가사/댓글이 모두 비어 있습니다. 원본 데이터의 필드를 확인하세요.")
    print(f"텍스트 조각 {len(flat_chunks)}개 임베딩 중...")
    vectors = model.encode(flat_chunks, batch_size=32, normalize_embeddings=True, show_progress_bar=True)

    rows = []
    missing = 0
    for row in recommendations:
        sid = str(row["song_id"])
        qtext = row.get("encoded_query") or row["query"]
        if sid not in song_chunks:
            missing += 1
            continue
        start, end, lyric_count = song_chunks[sid]
        if start == end:
            missing += 1
            continue
        similarities = vectors[start:end] @ query_vectors[qtext]
        lyric_max = float(np.max(similarities[:lyric_count])) if lyric_count else None
        comment_max = float(np.max(similarities[lyric_count:])) if end-start > lyric_count else None
        # 댓글은 해석/감상 등 잡음이 많으므로 가사에 더 높은 비중을 둠.
        if lyric_max is not None and comment_max is not None:
            score = 0.75 * lyric_max + 0.25 * comment_max
        else:
            score = lyric_max if lyric_max is not None else comment_max
        score = max(-1.0, min(1.0, float(score)))
        rows.append({**row, "relevance": relevance_from_similarity(score),
                     "semantic_similarity": round(score, 5),
                     "lyrics_similarity": round(lyric_max, 5) if lyric_max is not None else "",
                     "comment_similarity": round(comment_max, 5) if comment_max is not None else ""})

    # 원래 컬럼 유지 + 검증 가능한 근거 점수 저장.
    extra = ["semantic_similarity", "lyrics_similarity", "comment_similarity"]
    write_csv(labels_path, rows, label_fields + extra)
    print(f"자동 평가 완료: {len(rows)}건, 원본 텍스트 누락: {missing}건")
    print(f"결과: {labels_path}")
    print("주의: 자동 관련성 점수는 학습 Teacher와 동일한 모델의 프록시 지표이며 독립 평가가 아닙니다.")
