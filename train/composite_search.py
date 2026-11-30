
import argparse
import json
import math
import re
import time
import unicodedata

from pathlib import Path

from train.music_pipeline import search
from train.query_analyzer import analyze_query
from train.query_translation import prepare_query


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "train" / "model_data_final"

DEFAULT_QUERY = "슬프지만 슬픔을 이겨내려는 의지가 담긴 노래"

CONTEXT_WEIGHT = 0.3
EMOTION_WEIGHT = 0.7

GEOMETRIC_WEIGHT = 0.8
MINIMUM_WEIGHT = 0.2

ALL_SONGS = 1000000


# 코사인 유사도 범위 처리
def positive_score(score):
    return max(0.0, min(1.0, float(score)))


# 가중 기하평균
def weighted_geometric_mean(scores, weights):

    if len(scores) != len(weights) or not scores:
        raise ValueError("점수와 가중치 개수가 올바르지 않습니다.")

    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("올바르지 않은 가중치입니다.")

    total_weight = sum(weights)

    if total_weight <= 0:
        raise ValueError("가중치 합은 0보다 커야 합니다.")

    result = 1.0

    for score, weight in zip(scores, weights):

        if weight == 0:
            continue

        score = positive_score(score)

        result *= score ** (weight / total_weight)

    return result


# 감정 간 균형 보정
def balanced_emotion_score(scores, weights):

    geometric_score = weighted_geometric_mean(
        scores,
        weights
    )

    active_scores = [
        positive_score(score)
        for score, weight in zip(scores, weights)
        if weight > 0
    ]

    minimum_score = min(active_scores)

    balanced_score = (
        GEOMETRIC_WEIGHT * geometric_score
        + MINIMUM_WEIGHT * minimum_score
    )

    return geometric_score, minimum_score, balanced_score


# 제목 정규화
def normalize_title(title):

    title = unicodedata.normalize("NFKC", title)

    title = title.lower().strip()

    # 괄호 안의 버전 정보 제거
    title = re.sub(
        r"[\(\[][^)\]]*(live|remaster|version|acoustic|remix)[^)\]]*[\)\]]",
        "",
        title
    )

    # 제목 뒤 버전 정보 제거
    title = re.sub(
        r"\s*[-–—]\s*(live|remaster|version|acoustic|remix).*$",
        "",
        title
    )

    # 특수문자 정리
    title = re.sub(r"[^\w\s]", "", title)

    title = re.sub(r"\s+", " ", title)

    return title.strip()


# 동일 제목 음악 중복 제거
def remove_duplicates(results, top_k):

    selected = []
    seen_titles = set()

    for song in results:

        title = normalize_title(
            song.get("title", "")
        )

        if not title:
            title = str(song["music4all_id"])

        if title in seen_titles:
            continue

        seen_titles.add(title)

        selected.append(song)

        if len(selected) >= top_k:
            break

    return selected


# HAN 검색 함수
def han_search(output, query, top_k, device):

    return search(
        output=output,
        query=query,
        top_k=top_k,
        device=device,
        allow_model_download=True
    )


# 통합 검색
def smart_search(
    query,
    output=MODEL_DIR,
    top_k=10,
    device="auto",
    context_weight=CONTEXT_WEIGHT,
    deduplicate=True
):

    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")

    if not 0 <= context_weight <= 1:
        raise ValueError("문맥 가중치는 0~1이어야 합니다.")

    start_time = time.perf_counter()

    emotion_weight = 1.0 - context_weight

    analysis = analyze_query(query)

    intents = analysis["intents"]

    # 번역 보완
    prepared = prepare_query(query)

    context_query = prepared["query"]

    # ==================================
    # 1. 단일 감정 검색
    # ==================================

    if len(intents) < 2:

        result = han_search(
            output,
            context_query,
            ALL_SONGS if deduplicate else top_k,
            device
        )

        results = result["results"]

        if deduplicate:
            results = remove_duplicates(results, top_k)
        else:
            results = results[:top_k]

        return {
            **result,
            "query": query,
            "mode": "single",
            "intents": intents,
            "translation_method": prepared["method"],
            "deduplicate": deduplicate,
            "search_time_seconds": (
                time.perf_counter() - start_time
            ),
            "results": results
        }

    # ==================================
    # 2. 전체 문맥 검색
    # ==================================

    print("검색 중: 전체 문맥")

    context_result = han_search(
        output,
        context_query,
        ALL_SONGS,
        device
    )

    context_scores = {
        song["music4all_id"]: float(song["score"])
        for song in context_result["results"]
    }

    song_metadata = {
        song["music4all_id"]: song
        for song in context_result["results"]
    }

    # ==================================
    # 3. 감정별 검색
    # ==================================

    emotion_scores = {}

    for intent in intents:

        print(f"검색 중: {intent['name']}")

        result = han_search(
            output,
            intent["query"],
            ALL_SONGS,
            device
        )

        emotion_scores[intent["id"]] = {
            song["music4all_id"]: float(song["score"])
            for song in result["results"]
        }

    # 공통 음악 ID 추출
    common_ids = set(context_scores)

    for scores in emotion_scores.values():
        common_ids.intersection_update(scores)

    weights = [
        float(intent["weight"])
        for intent in intents
    ]

    results = []

    # ==================================
    # 4. 최종 유사도 계산
    # ==================================

    for song_id in common_ids:

        scores = [
            emotion_scores[intent["id"]][song_id]
            for intent in intents
        ]

        geometric, minimum, balanced = (
            balanced_emotion_score(scores, weights)
        )

        context_score = context_scores[song_id]

        final_score = (
            context_weight * positive_score(context_score)
            + emotion_weight * balanced
        )

        details = {
            intent["id"]: score
            for intent, score in zip(intents, scores)
        }

        results.append({
            **song_metadata[song_id],

            "context_score": context_score,

            "emotion_scores": details,

            "geometric_score": geometric,

            "minimum_emotion_score": minimum,

            "balanced_emotion_score": balanced,

            "score": final_score
        })

    # 최종 유사도 기준 정렬
    results.sort(
        key=lambda song: (
            -song["score"],
            str(song["music4all_id"])
        )
    )

    # ==================================
    # 5. 동일 곡 중복 제거
    # ==================================

    if deduplicate:
        results = remove_duplicates(results, top_k)
    else:
        results = results[:top_k]

    elapsed = time.perf_counter() - start_time

    return {
        "query": query,

        "encoded_query": context_result.get(
            "encoded_query",
            context_query
        ),

        "mode": "composite",

        "algorithm": "context_balanced_geometric",

        "translation_method": prepared["method"],

        "context_weight": context_weight,

        "emotion_weight": emotion_weight,

        "geometric_weight": GEOMETRIC_WEIGHT,

        "minimum_weight": MINIMUM_WEIGHT,

        "deduplicate": deduplicate,

        "intents": intents,

        "search_time_seconds": elapsed,

        "results": results
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default=DEFAULT_QUERY
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_DIR
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    parser.add_argument(
        "--context-weight",
        type=float,
        default=CONTEXT_WEIGHT
    )

    parser.add_argument(
        "--no-deduplicate",
        action="store_true"
    )

    args = parser.parse_args()

    result = smart_search(
        query=args.query,
        output=args.output,
        top_k=args.top_k,
        device=args.device,
        context_weight=args.context_weight,
        deduplicate=not args.no_deduplicate
    )

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))

    result_dir = BASE_DIR / "evaluation_results"

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_path = result_dir / "composite_results.json"

    result_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n저장 위치:", result_path)


if __name__ == "__main__":
    main()
