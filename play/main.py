
import sys
import json

from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from train.composite_search import smart_search


MODEL_DIR = BASE_DIR / "train" / "model_data_final"

RESULT_DIR = (
    BASE_DIR
    / "evaluation_results"
    / "search_history"
)


def save_result(result):

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = datetime.now().strftime(
        "search_%Y%m%d_%H%M%S_%f.json"
    )

    path = RESULT_DIR / filename

    path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    return path


def main():

    print("=" * 50)
    print("          AI 음악 추천 시스템")
    print("          HAN 개선 검색 모델")
    print("=" * 50)

    if not MODEL_DIR.exists():

        print("모델 폴더를 찾을 수 없습니다.")

        print(MODEL_DIR)

        return

    while True:

        query = input(
            "\n원하는 음악을 한글로 입력하세요 (종료: q): "
        ).strip()

        if query.lower() == "q":

            print("프로그램을 종료합니다.")

            break

        if not query:

            print("문장을 입력해 주세요.")

            continue

        try:

            print("\n음악을 검색하고 있습니다...")

            result = smart_search(
                query=query,
                output=MODEL_DIR,
                top_k=10,
                device="auto",
                context_weight=0.3,
                deduplicate=True
            )

            print("\n========== 검색 의도 분석 ==========")

            print(
                "영어 검색어:",
                result.get("encoded_query", query)
            )

            print(
                "번역 방식:",
                result["translation_method"]
            )

            if result["mode"] == "composite":

                print("검색 방식: 개선된 복합 감정 검색")

                print("전체 문맥 가중치: 30%")

                print("복합 감정 가중치: 70%")

                print("감정 균형 보정: 적용")

                for intent in result["intents"]:

                    print(f"\n감정: {intent['name']}")

                    print(f"영어 검색어: {intent['query']}")

                    print(
                        f"감정 가중치: {intent['weight']:.0%}"
                    )

            else:

                print("검색 방식: 일반 HAN 검색")

            print("동일 제목 중복 제거: 적용")

            print("\n========== 추천 음악 TOP 10 ==========")

            for rank, song in enumerate(
                result["results"],
                1
            ):

                title = song.get("title", "제목 없음")

                artist = song.get("artist", "가수 정보 없음")

                print(f"\n{rank}. {title} - {artist}")

                if result["mode"] == "composite":

                    for intent in result["intents"]:

                        score = song["emotion_scores"][
                            intent["id"]
                        ]

                        print(
                            f"   {intent['name']} 유사도: "
                            f"{score:.4f}"
                        )

                    print(
                        f"   전체 문맥 유사도: "
                        f"{song['context_score']:.4f}"
                    )

                    print(
                        f"   가중 기하평균: "
                        f"{song['geometric_score']:.4f}"
                    )

                    print(
                        f"   최저 감정 유사도: "
                        f"{song['minimum_emotion_score']:.4f}"
                    )

                    print(
                        f"   균형 보정 유사도: "
                        f"{song['balanced_emotion_score']:.4f}"
                    )

                print(
                    f"   최종 유사도: {song['score']:.4f}"
                )

            print(
                f"\n검색 소요 시간: "
                f"{result['search_time_seconds']:.3f}초"
            )

            saved_path = save_result(result)

            print(f"결과 저장: {saved_path}")

        except Exception as e:

            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()