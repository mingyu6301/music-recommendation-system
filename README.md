# HAN 기반 음악 의미 검색 시스템

한국어 자연어 질의로 음악의 가사, 해석 댓글, 트랙/아티스트 태그, Wiki 정보를 반영한 의미 검색을 수행한다. Word2Vec(100차원), 양방향 GRU, 단어/문장 Attention을 사용하며 128차원 음악 벡터를 생성한다. 최종 모델은 Field/Query/Hard Negative 손실을 0.3/0.5/0.2로 결합하여 추가 학습했다. 복합 검색은 전체 문맥 30%, 감정 점수 70%를 결합한다. 감정 점수는 가중 기하평균 80%, 최소 점수 20%이다.

## 설치 및 실행 (Python 3.11, PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -X utf8 -m play.main
```

`train/model_data_final/`에 catalog.json, embeddings.pt, han.pt, song_vectors.pt, word_to_id.json 및 두 manifest가 있어야 한다. 최초 미등록 한국어 질의에는 MarianMT 모델 다운로드를 위한 인터넷 연결이 필요하다. 예: 외롭지만 위로받을 수 있는 노래.

## 최종 학습 결과

160개 학습용 및 40개 검증용 질의 후보에서 각각 572개, 160개 학습 쌍을 생성했다. 10 epoch, batch 8, LR 3e-5. 검증 손실 1.330632 → 0.919803. 이는 의사 라벨 기반 검증 손실이며 독립적인 검색 정확도가 아니다. 상세 기록은 results/finetune_report.json 참조.

## 평가

```powershell
python -X utf8 -m evaluation.evaluate collect
python -X utf8 -m evaluation.evaluate human
python -X utf8 -m evaluation.evaluate report
```

자동 평가(`python -X utf8 -m evaluation.evaluate auto`)는 별도 원본 데이터셋이 필요하다. 원본은 dataset/final_dataset.json 또는 final_dataset.zip에 둔다. 자동 평가는 학습 Teacher와 동일한 MiniLM을 사용하므로 독립적이지 않다. 평가 질의 일부는 번역 사전에 등록되어 있다. 기존 평가 코드는 원본에서 곡당 첫 발견 레코드를 사용하므로 전체 댓글을 대표하지 않는다. NDCG는 추천 목록 내부의 이상 순위를 기준으로 한다.

## 학습 재현 (선택)

검색에는 재학습이 필요하지 않다. 원본 데이터, 전체 학습 JSONL 및 기존 기반 체크포인트는 공개 저장소에서 제외한다. 데이터 재배포 권한을 확인해야 한다. 정확한 재현에는 query_pairs.json에 기록된 SHA-256과 일치하는 기반 HAN 체크포인트 및 동일한 전처리 산출물이 필요하다. 해당 파일을 train/model_data_base에 준비한 후:

```powershell
python -X utf8 -m train.fine_tune_han --source train/model_data_base --output train/model_data_retrained --pairs dataset/query_pairs.json --epochs 10 --batch-size 8 --lr 0.00003
python -X utf8 -m train.music_pipeline embed --output train/model_data_retrained
```

새로 학습한 결과는 기존 최종 가중치를 덮어쓰지 않는다. 원본 데이터 변환은 `python -m dataset.prepare_final_dataset --input dataset/final_dataset.json --output dataset`으로 실행한다. 이후 `python -m train.music_pipeline prepare --source dataset --output train/model_data_base`로 전처리하고 word2vec/train/embed 명령에 동일한 --output을 사용한다. 새로 생성한 기반 모델은 기존 체크포인트 해시와 다를 수 있으므로 그 경우 prepare_query_data로 의사 라벨을 다시 생성하고 새 쌍 파일을 지정해야 한다.

## 한계

가사 및 텍스트 의미 기반 검색으로 실제 음향이나 개인 청취 이력은 사용하지 않는다. 규칙 기반 감정 분석과 번역 사전은 미등록 표현에서 한계가 있다. 라이브러리 버전은 원래 학습 환경의 정확한 고정 버전이 아니며 실제 실행 환경에서 확인해야 한다.
