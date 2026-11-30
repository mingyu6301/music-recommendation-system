
import re


EMOTIONS = {
    "sadness": {
        "name": "슬픔",
        "keywords": ["슬픔", "슬픈", "슬프", "우울", "눈물", "悲傷"],
        "query": "A song expressing sadness and grief"
    },
    "recovery": {
        "name": "극복",
        "keywords": [
            "극복", "이겨", "견뎌", "버티", "포기하지",
            "희망", "다시 일어", "앞으로 나아"
        ],
        "query": (
            "A song about resilience, finding hope, "
            "staying strong and moving forward"
        )
    },
    "loneliness": {
        "name": "외로움",
        "keywords": ["외로", "고독", "쓸쓸", "외롭"],
        "query": "A song expressing loneliness and isolation"
    },
    "comfort": {
        "name": "위로",
        "keywords": ["위로", "치유", "힐링", "위안", "토닥"],
        "query": "A comforting song about emotional healing and support"
    },
    "heartbreak": {
        "name": "이별",
        "keywords": ["이별", "헤어", "실연", "떠나간"],
        "query": "A song about heartbreak and losing someone you love"
    },
    "love": {
        "name": "사랑",
        "keywords": ["사랑", "설렘", "로맨틱", "연애"],
        "query": "A romantic song expressing love and affection"
    },
    "happiness": {
        "name": "행복",
        "keywords": ["행복", "신나", "즐거", "기쁨", "유쾌"],
        "query": "A joyful and upbeat song expressing happiness"
    },
    "confidence": {
        "name": "자신감",
        "keywords": ["자신감", "용기", "도전", "동기부여"],
        "query": "An empowering song about courage and self-confidence"
    },
    "calm": {
        "name": "평온",
        "keywords": ["잔잔", "편안", "평온", "차분"],
        "query": "A calm and peaceful song"
    },
    "nostalgia": {
        "name": "그리움",
        "keywords": ["그리움", "그리운", "추억", "회상"],
        "query": "A nostalgic song about memories and longing"
    },
    "anger": {
        "name": "분노",
        "keywords": ["분노", "화가", "화난", "격렬"],
        "query": "A song expressing anger and frustration"
    }
}


def analyze_query(query):
    detected = []

    # 단순 키워드 분석이 부정 표현을 잘못 해석하는 것을 방지
    if re.search(
        r"않[은는게]|아닌|말고|없이|싫|제외",
        query
    ):
        return {
            "mode": "single",
            "query": query,
            "intents": []
        }

    # 감정 및 주제 키워드 탐색
    for emotion_id, emotion in EMOTIONS.items():
        positions = [
            query.find(word)
            for word in emotion["keywords"]
            if word in query
        ]

        if positions:
            detected.append({
                "id": emotion_id,
                "name": emotion["name"],
                "query": emotion["query"],
                "position": min(positions)
            })

    detected.sort(key=lambda item: item["position"])

    # 이별 문장의 사랑은 독립적인 감정으로 처리하지 않음
    ids = {item["id"] for item in detected}

    if "heartbreak" in ids:
        detected = [
            item for item in detected
            if item["id"] != "love"
        ]

    # 단일 감정 또는 감정 분석 실패
    if len(detected) < 2:
        return {
            "mode": "single",
            "query": query,
            "intents": detected
        }

    # 복합 감정 가중치 설정
    count = len(detected)

    for item in detected:
        item["weight"] = 1.0 / count

    # 극복 의지가 포함된 경우 우선순위 부여
    if "recovery" in ids:
        for item in detected:
            if item["id"] == "recovery":
                item["weight"] = 0.6
            else:
                item["weight"] = 0.4 / (count - 1)

    # 역접 표현이 있으면 뒤쪽 감정을 강조
    else:
        contrast = re.search(
            r"지만|으나|그러나|그렇지만",
            query
        )

        if contrast:
            after = [
                item for item in detected
                if item["position"] >= contrast.end()
            ]

            before = [
                item for item in detected
                if item["position"] < contrast.end()
            ]

            if after and before:
                for item in before:
                    item["weight"] = 0.4 / len(before)

                for item in after:
                    item["weight"] = 0.6 / len(after)

    return {
        "mode": "composite",
        "query": query,
        "intents": detected
    }
