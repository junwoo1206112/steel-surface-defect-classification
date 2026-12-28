# 사전등록 — 다중 seed·새 분할·입력 변형 조건 실험 (2026-12-28)

이 문서는 **어떤 새 학습도 실행하기 전에** 작성했다. 외부 포트폴리오 평가의 지적("`1.0000`은 단일 데이터셋·단일 분할 결과이므로, 새로운 데이터 조건에서 성능이 얼마나 떨어지는지 확인하고 오경보·누락 사례와 평가 조건을 함께 공개하라")에 대응하는 실험 설계다. 결과를 본 뒤 이 문서의 목표·조건·판독 기준을 바꾸지 않는다.

## 1. 실험 조건 (결과 전 확정)

| 조건 | 분할 | 훈련 seed | 데이터 | 목적 |
|---|---|---|---|---|
| A | manifest.csv (분할 seed 42) | 42 (2026-11-14 기존 결과) | NEU-CLS 1,799장 | 기준선 (재사용, 재학습 없음) |
| B | manifest.csv (분할 seed 42 고정) | 7, 123, 2026, 3407 (신규) | 동일 | 동일 분할에서의 **훈련 seed 안정성** |
| C | data/processed_split7/manifest.csv (분할 seed 7, 신규 생성) | 7 (신규) | 동일 | **새 분할 조건** — 단일 분할 비판의 직접 대응 |
| D | 검증 분할(val 270)에 결정론 입력 변형 | seed-42 체크포인트로 측정 | 동일 | **입력 변형 조건** (noise σ15/σ30, blur r1/r3, brightness 0.6/1.4) — 조건별 정확도·평균 신뢰도에 더해 **per-class 혼동행렬(오경보·누락)을 이번에 추가 측정** |

- 조건 B·C의 학습 프로토콜은 기존 baseline과 완전 동일: ResNet18(ImageNet 전이), SGD(momentum 0.9, lr 0.01, wd 1e-4), CosineAnnealingLR, 20 epochs, batch 32, `torch.use_deterministic_algorithms(True)`, 증강 없음(`baseline`).
- 조건 C는 `scripts/prepare_data.py --input data/raw/NEU-CLS --out-dir data/processed_split7 --seed 7`로 새 manifest를 만들고 `defect_cls.evaluate`의 checkpoint-manifest SHA 일치 검증을 통과해야 한다. 새 분할 생성은 `data/processed/manifest.csv`를 덮어쓰지 않는다. 다만 이번 작업에서 기존 Git 기준선의 이미지 경로 접두사가 로컬 checkpoint의 기록과 달라, 기준선 manifest를 로컬 checkpoint가 참조하는 SHA-256(`3f579219…`)에 맞춰 재생성했다. 이 변경은 Git diff에 포함되며 원래 커밋본 SHA-256은 `b495dd60…`이다.

## 2. seed 선택 규칙 (체리피킹 방지 서약)

- 훈련 seed 7, 123, 2026, 3407과 분할 seed 7은 **성능과 무관하게 2026-12-28 사전에 임의로 선정**했다.
- 실행을 시작한 seed는 **전부 보고한다**. 특정 seed 결과가 낮다고 누락·대체하지 않는다.
- 학습이 실패한 seed는 실패로 기록하고 다른 seed로 바꾸지 않는다.

## 3. 사전 기대치와 1차 판독값

- NEU-CLS(1,799장, 6류)와 ResNet18 전이학습은 층화 임의 분할의 깨끗한 test split에서 **포화(≈1.0000) 가능성이 높다**. 문헌·기존 seed-42 결과(1.0000)가 이를 시사한다.
- 따라서 이 실험의 **1차 판독값은 clean 정확도가 아니라**: ① 조건 D의 변형별 정확도·신뢰도(과신뢰 포함), ② 조건별 **per-class 혼동행렬에서의 오경보·누락 건수**, ③ 캘리브레이션(ECE·Brier)이다.
- 조건 B에서 전 seed 1.0000이 관측되면, 그 의미는 "동일 데이터셋·동일 분할 안에서의 seed 간 일치(훈련 안정성)"이지 **일반화·강건성이 아니다**. 조건 C(새 분할)의 결과 역시 동일 데이터셋 내 재분할이며 외부 도메인 데이터가 아니다.

## 4. 보고 원칙

- 모든 지표에 분모를 붙인다: test 270(류별 45), val 270(류별 45), seed 수, 변형 조건 수.
- 혼동행렬은 조건별로 전체 공개하고, 비대각 원소를 오경보(다른 결함으로 분류)·누락(결함을 정상 아님에도 오분류) 사례로 읽는 방식을 명시한다.
- bootstrap 95% CI는 고정 test split 내 변동성만 추정하며 cross-seed·cross-split·cross-domain 분산이 아님을 유지한다(기존 test-metrics.json `note` 표기 준수).
- 조건 A의 2026-11-14 수치는 환경 정합(아래 §5)을 확인한 뒤 재사용하며 재학습하지 않는다.

## 5. 실행 환경 (seed-42 학습과의 정합 확인)

- Python 3.12.10, torch 2.13.0+cu126, torchvision 0.28.0+cu126, CUDA 사용 가능(RTX 3070) — seed-42 학습 시점(2026-11-14) 기록과 동일함을 2026-12-28 실행 전에 확인했다.
- 각 seed의 산출물은 기존과 동일 구조로 보존한다: `checkpoint.pt`, `history.json`, `test-metrics.json`(manifest SHA 포함), `confusion-matrix.csv/png`.
- 조건 B 5개(42 포함) test-metrics.json은 `scripts/aggregate_seed_metrics.py`(동일 manifest SHA 요구)로 집계한다. 조건 C는 manifest가 다르므로 집계기 대상에서 제외하고 별도 보고한다.

## 6. 이 실험이 하지 않는 것

- 외부 데이터셋·현장 이미지·도메인 이동(OOD) 평가가 아니다(조건 D는 결정론 합성 변형).
- 결함 위치 탐지·세그멘테이션이 아니다(분류만).
- GPU 재학습 결과를 실제 현장 성능으로 해석하지 않는다.
