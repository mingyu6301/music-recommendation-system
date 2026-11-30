
import re


# 자주 사용하는 검색어의 영어 문장 매핑
QUERY_TRANSLATIONS = {
    "슬프지만 슬픔을 이겨내려는 의지가 담긴 노래":
        "A sad song about overcoming grief and finding hope",

    "외롭지만 위로받을 수 있는 노래":
        "A song about loneliness that offers comfort and emotional support",

    "이별의 아픔을 극복하는 노래":
        "A song about healing and moving on after a painful breakup",

    "신나면서 자신감을 주는 노래":
        "An upbeat song that makes you feel confident and empowered",

    "혼자 있는 밤에 외로운 노래":
        "A song about feeling lonely at night when you are alone",

    "슬프고 외롭지만 희망적인 노래":
        "A song expressing sadness and loneliness while finding hope",

    "사랑하는 사람과 헤어져 슬픈 노래":
        "A sad song about breaking up with someone you love",

    "신나고 행복한 기분을 느낄 수 있는 노래":
        "An upbeat song that makes you feel happy",

    "혼자 있는 밤에 외로움을 표현하는 노래":
        "A song expressing loneliness at night",

    "새로운 도전을 시작할 때 자신감을 주는 노래":
        "A song that gives you confidence to start a new challenge"
}


def normalize_query(query):
    query = query.strip()

    # 연속된 공백 정리
    query = re.sub(r"\s+", " ", query)

    # 문장 끝 특수문자 제거
    query = query.rstrip(".!?")

    return query


def prepare_query(query):
    normalized = normalize_query(query)

    # 등록된 문장은 직접 영어 검색어 사용
    if normalized in QUERY_TRANSLATIONS:
        return {
            "query": QUERY_TRANSLATIONS[normalized],
            "method": "dictionary"
        }

    # 등록되지 않은 문장은 기존 번역 모델 사용
    return {
        "query": query,
        "method": "original"
    }
