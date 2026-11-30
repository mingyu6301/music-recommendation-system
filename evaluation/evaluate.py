import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))


MODEL_DIR = BASE_DIR / "train" / "model_data_final"
EVAL_DIR = BASE_DIR / "evaluation"
RESULT_DIR = BASE_DIR / "evaluation_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

QUERIES = EVAL_DIR / "queries.json"
RECOMMENDATIONS = RESULT_DIR / "recommendations.csv"
AUTO_LABELS = RESULT_DIR / "auto_labels.csv"
HUMAN_LABELS = RESULT_DIR / "human_labels.csv"
REPORT = RESULT_DIR / "metrics.json"

FIELDS = [
    "query_id", "query", "rank", "song_id",
    "title", "artist", "score", "encoded_query"
]

LABEL_FIELDS = FIELDS + ["relevance"]


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_queries():
    return json.loads(QUERIES.read_text(encoding="utf-8"))


def collect(top_k=10):
    from train.composite_search import smart_search
    queries = load_queries()
    rows = []

    for item in queries:
        print(f"\n검색 중: {item['query']}")

        result = smart_search(
            output=MODEL_DIR,
            query=item["query"],
            top_k=top_k,
            device="auto",
            deduplicate=True
        )

        for rank, song in enumerate(result["results"], 1):
            rows.append({
                "query_id": item["query_id"],
                "query": item["query"],
                "rank": rank,
                "song_id": str(song["music4all_id"]),
                "title": song.get("title", ""),
                "artist": song.get("artist", ""),
                "score": song["score"],
                "encoded_query": result["encoded_query"]
            })

    if AUTO_LABELS.exists() or HUMAN_LABELS.exists():
        raise FileExistsError("기존 평가 CSV를 별도 보관한 후 collect를 다시 실행하세요.")
    write_csv(RECOMMENDATIONS, rows, FIELDS)
    print(f"\n추천 결과 {len(rows)}건 저장 완료")
    print(RECOMMENDATIONS)


def automatic_evaluation():
    """학습 의사 라벨과 동일한 Teacher 모델로 가사/댓글 의미 유사도를 평가합니다."""
    from evaluation.semantic_auto import run_semantic_auto
    run_semantic_auto(
        recommendations_path=RECOMMENDATIONS,
        labels_path=AUTO_LABELS,
        dataset_dir=BASE_DIR / "dataset",
        read_csv=read_csv,
        write_csv=write_csv,
        label_fields=LABEL_FIELDS,
    )


def human_evaluation():
    recommendations = read_csv(RECOMMENDATIONS)
    existing = {
        (r["query_id"], r["song_id"]): r
        for r in read_csv(HUMAN_LABELS)
    }

    for row in recommendations:
        key = (row["query_id"], row["song_id"])

        if key in existing:
            continue

        print("\n" + "=" * 50)
        print("질문:", row["query"])
        print("추천 순위:", row["rank"])
        print("노래:", row["title"])
        print("가수:", row["artist"])
        print("0=부적합, 1=일부 관련, 2=적합, 3=매우 적합")

        while True:
            value = input("평가 점수 (0~3, q=종료): ").strip()

            if value.lower() == "q":
                print("현재까지 평가한 결과를 저장했습니다.")
                return

            if value in ("0", "1", "2", "3"):
                existing[key] = {
                    **row,
                    "relevance": int(value)
                }
                write_csv(
                    HUMAN_LABELS,
                    list(existing.values()),
                    LABEL_FIELDS
                )
                break

            print("0~3 중 하나를 입력하세요.")

    print("\n사람 평가 완료!")


def dcg(scores):
    return sum(
        (2 ** score - 1) / math.log2(i + 2)
        for i, score in enumerate(scores)
    )


def calculate_metrics(scores, k=10):
    scores = scores[:k]

    if len(scores) != k:
        return None

    precision = sum(s >= 2 for s in scores) / k

    ideal = dcg(sorted(scores, reverse=True))
    ndcg = dcg(scores) / ideal if ideal else 0.0

    mrr = 0.0
    for rank, score in enumerate(scores, 1):
        if score >= 2:
            mrr = 1.0 / rank
            break

    return {
        "Precision@10": precision,
        "NDCG@10": ndcg,
        "MRR@10": mrr,
        "MeanRelevance": sum(scores) / k
    }


def summarize(path, k=10):
    grouped = defaultdict(list)

    for row in read_csv(path):
        grouped[row["query_id"]].append(row)

    results = []

    for query_id, rows in grouped.items():
        rows.sort(key=lambda r: int(r["rank"]))

        # 1~K위가 모두 평가된 문장만 포함
        ranks = [int(r["rank"]) for r in rows[:k]]
        if ranks != list(range(1, k + 1)):
            continue

        scores = [
            int(r["relevance"])
            for r in rows[:k]
        ]

        metrics = calculate_metrics(scores, k)
        if metrics:
            results.append(metrics)

    if not results:
        return {"evaluated_queries": 0, "metrics": {}}

    averages = {
        key: round(
            sum(r[key] for r in results) / len(results),
            4
        )
        for key in results[0]
    }

    return {
        "evaluated_queries": len(results),
        "metrics": averages
    }


def report():
    output = {
        "automatic": summarize(AUTO_LABELS),
        "human": summarize(HUMAN_LABELS)
    }

    REPORT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n========== 성능 평가 결과 ==========")

    for name, result in output.items():
        print(f"\n[{name}]")
        print("평가 완료 문장:", result["evaluated_queries"])

        for metric, value in result["metrics"].items():
            print(f"{metric}: {value:.4f}")

    print(f"\n저장 위치: {REPORT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["collect", "auto", "human", "report"]
    )
    parser.add_argument("--top-k", type=int, choices=[10], default=10)

    args = parser.parse_args()

    if args.command == "collect":
        collect(args.top_k)
    elif args.command == "auto":
        automatic_evaluation()
    elif args.command == "human":
        human_evaluation()
    elif args.command == "report":
        report()


if __name__ == "__main__":
    main()
