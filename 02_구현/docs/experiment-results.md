# 실험 결과 리포트 (experiment-results)

> 측정 일자: 2026-09-09 · 회귀 검증: 2026-11-14(13절) · 모든 수치는 이 저장소의 스크립트로 재현 가능하다. 추정 수치는 없다.

## 1. 공통 실험 계약

| 항목 | 값 |
| --- | --- |
| 데이터 | NEU-CLS(공식 배포본) 1,800장 중 SHA-256 중복 1장 제외 → **1,799장 사용** |
| 클래스 | crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches (6) |
| 분할 | stratified 70/15/15, seed=42 → train 1,259 / val 270 / test 270 |
| 모델 | ResNet18 (ImageNet 사전학습 `IMAGENET1K_V1`), fc 교체 → 6클래스 |
| 입력 | 200×200 RGB 변환(그레이스케일 3채널 반복), ImageNet 정규화 |
| 옵티마이저 | SGD(momentum=0.9), lr=0.01, weight_decay=1e-4, CosineAnnealingLR |
| 학습 | epochs=20, batch=32, seed=42, 모델 선택 기준 = **val macro F1** |
| 환경 | RTX 3070 8GB / i7-12700 / RAM 15.8GB / Windows 11 (10.0.26200) / Python 3.12.10 / torch 2.13.0+cu126 |
| 결정론 설정 | `torch.use_deterministic_algorithms(True, warn_only=True)`, cudnn.deterministic=True |

- test set은 모델 선택·증강 선택에 **사용하지 않았다**.
- 증강 파이프라인: baseline `Resize→ToTensor→Normalize`, augmented `Resize→HFlip(0.5)→VFlip(0.5)→Rotation(10°, fill=0)→ToTensor→Normalize`. 한 실험에서 바뀌는 것은 증강 하나뿐이다.

## 2. 학습·평가 결과 (동일 test set, n=270)

| 실험 | best epoch (val 기준) | val macro F1 | test Accuracy | test macro F1 | 클래스별 P/R/F1 | 학습 시간(20 ep) |
| --- | --- | --- | --- | --- | --- | --- |
| baseline (증강 없음) | 5 | 1.0000 | **1.0000** | **1.0000** | 전 클래스 1.0000 | 64.4s |
| augmented (기본 증강) | 12 | 1.0000 | **1.0000** | **1.0000** | 전 클래스 1.0000 | 62.9s |

**confusion matrix**: 두 실험 모두 비대각 원소 0 (오분류 없음). 산출물: `data/artifacts/<experiment>/confusion-matrix.{csv,png}`, `test-metrics.json`.

### 정직한 해석 (중요)

- **증강의 우위를 주장할 수 없다.** 두 실험 모두 test 지표가 포화(1.0000)였다. NEU-CLS 6클래스는 ImageNet 사전학습 모델에 쉬운 벤치마크이며, 이는 공개 리포트들과도 부합하는 알려진 특성이다.
- 관찰된 유일한 차이는 **수렴 속도**다: baseline은 5 에포크에서 val macro F1 1.0000에 도달했고, augmented는 12 에포크에 도달했다. 이 데이터에서는 증강이 수렴을 늦추는 방향으로 관찰됐다.
- 100% 수치를 "실무 검출 성능"으로 읽으면 안 된다. 실제 라인 데이터는 분포 변이·조명·해상도 차이가 있으며, 본 실험은 공개 데이터 기반 재현 실험이다.

## 3. seed 고정 재실행 (재현 검증)

- 동일 명령 재실행(같은 seed=42, 같은 GPU)에서 epoch별 학습/val 지표가 **모두 동일**함을 확인했다(`history.json`에서 `elapsed_seconds`만 제외하고 비교 시 완전 일치).
- test-metrics.json도 `checkpoint` 경로 필드를 제외하면 완전 일치했다. 현재 평가는 `manifest_sha256`도 기록해, 향후 서로 다른 학습 seed의 완료된 결과를 같은 분할에서만 집계할 수 있게 한다.
- 임시 검증 산출물(`data/artifacts/_repro_check`)은 검증 후 삭제했다.

## 4. 단일 이미지 추론 벤치마크 (batch=1)

입력: 실제 이미지 1장(`Cr_1.bmp`, 200×200), warm-up 10회, 측정 200회, `torch.no_grad()`, CUDA는 `synchronize` 후 측정.

**측정 시점의 시스템 상태가 지연시간을 크게 좌우한다는 사실이 두 조건 비교로 확인됐다.** 같은 체크포인트·같은 입력에서:

| 시스템 상태 | CPU p50 | CPU p95 | CUDA p50 | CUDA p95 |
| --- | --- | --- | --- | --- |
| 저부하(유휴 근사) 세션 | 10.420~11.674ms | 12.144~13.339ms | 1.654~1.866ms | 2.478~3.260ms |
| 부하 경합(게임 등 GPU/CPU 사용 중) 세션 | 50.699ms (5회 분포 50.579~54.354) | 55.408ms | 6.155ms (5회 분포 5.946~6.915) | 8.458~8.596ms |

- 세션 내 5회 반복 분포: CPU p50 mean 52.459ms(stdev 1.757), CUDA p50 mean 6.467ms(stdev 0.385) — `data/artifacts/variance/benchmark-variance.json`
- 같은 조건이어도 세션 간 차이가 **4~5배**에 달했다. 세션 내 분포는 좁았다(변동의 대부분은 세션 간).
- canonical 산출물(`benchmark.json`)은 부하 경합 세션의 마지막 표준 실행 값이다. 개별 실행 파일은 `data/artifacts/variance/run_*.json`에 보존됐다.
- **결론**: 단건 지연시간 수치는 "당시 시스템 상태의 측정값"이며 절대 성능으로 인용할 수 없다. 벤치마크 재현 시 시스템 상태(실행 중 프로세스, GPU 점유)를 함께 기록해야 한다.
- 이 수치로 **실시간 검사 성능이나 현장 적용 가능성을 주장하지 않는다**. 사전학습 가중치 로드·모델 빌드 시간은 p50/p95에서 제외됐다(단건 추론만 측정).

## 5. 신뢰도 임계값 근거 (0.60)

val 270장 전수 신뢰도 스캔 (`scripts/confidence_scan.py`):

| 실험 | min | p1 | p5 | p50 | mean | 0.60 미만 건수 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | **0.499537** | 0.961207 | 0.999032 | 0.999999 | 0.997177 | 1건 |
| augmented | 0.621798 | 0.956331 | 0.996240 | 1.0 | 0.996740 | 0건 |

- baseline의 val 최저 신뢰도(0.4995)는 임계값 0.60보다 낮다. 즉, 임계값 0.60은 **정답으로 분류된 val 이미지 1건을 '재검토 필요'로 플래그하는 보수적 설정**이다.
- 이는 clean validation 이미지에서의 탐색적 보수 동작 확인일 뿐, 외부 OOD(분포 밖) 업로드에 대한 성능 증거는 아니다.
- 초기값 0.60을 유지한다. 근거·조정은 `docs/experiment-results.md`와 `confidence-scan-val.json`에 기록돼 있다.

## 6. 데이터 준비 검증 요약

- 1,800장 전부 정상 디코딩, 모두 200×200, 6클래스 × 300장 정확.
- **완전 중복 1쌍 발견(`Pa_101.bmp` = `Pa_105.bmp`, SHA-256 `6833002b…65af2`)** — 초기 seed=42 분할에서 train/val에 갈라져 배정되는 실제 누수 위험을 확인했고, 분할 전 중복 제외 정책으로 해결했다(사용 1,799장). 배제 내역은 `data-quality.json`에 기록.
- 누수 검사: 어떤 파일명도 두 split에 동시 존재하지 않음(`prepare_data.py` 자동 검사).

## 7. 테스트

- 자동 테스트: 2026-11-14 코드 기준 전체 pytest **128개 통과**. 명령: `python -m pytest -q -p no:cacheprovider --basetemp="$env:TEMP\opencode\pytest-tmp"`
- 기존 문서의 **83개** 표기는 현재 테스트 파일 수(수정 전 90개)와 불일치했다. 2026-11-14 검증에서 수정 전 89 통과·1 실패(OpenCV 얇은 구조 마스크)를 확인해 결함을 고쳤고, 테스트 수를 실제 값으로 동기화했다. 이 실행은 CPU·합성 fixture 환경이며 실제 데이터/GPU 학습 수치를 새로 만들지 않았다.
- 참고: Windows 기본 pytest 임시폴더(`%TEMP%\pytest-of-<user>`)에 권한 오류(WinError 5)가 발생하는 환경이므로 basetemp를 지정한다.
- 커버: 클래스 파싱(약어 포함), NEU-CLS 입력 계약(1,800장·6×300·200×200) 강제, stratified 분할 비율·결정론·분리, 프로젝트 기준 manifest 경로, 업로드 파일·픽셀 제한, 안전 checkpoint 로드와 CPU smoke test, 동일 manifest SHA-256 기반 seed 결과 집계, 산출물 seed 분리, 지표 계약, 완전·근접 중복 검사, ZIP 경로 탈출 방지 등.

### 다중 seed 결과 집계 도구의 범위

- `scripts/aggregate_seed_metrics.py`는 이미 측정된 `test-metrics.json`만 읽고, 각 파일의 `manifest_sha256`가 현재 manifest와 완전히 일치하는 **최소 2개 고유 seed**일 때만 Accuracy·macro F1을 요약한다. 각 지표는 `n`, `mean`, `sample_stddev`, `min`, `max`를 원시 float로 기록한다.
- 이 도구는 학습·추론을 실행하지 않으며, 이 변경에서는 다중-seed 학습이나 새 성능 수치를 생성하지 않았다. 충분한 독립 실행 결과가 있을 때에만 그 결과와 실행 조건을 별도 기록한다.

## 8. 입력 채널 대안 비교 (grayscale1ch, 보조 실험)

- 목적: "그레이스케일을 RGB 3채널로 복제해 투입하는 선택"에 대한 근거 확보.
- 방법: `conv1`을 1채널로 교체하고 ImageNet 사전학습 가중치를 **채널 축 평균**으로 초기화. 정규화는 단일 채널 통계(0.449/0.226) 사용. 그 외 조건은 baseline과 동일(seed=42, 증강 없음, 20 epochs).
- 실행: `python -m defect_cls.train --experiment grayscale1ch --input-channels 1 --device cuda`

| 실험 | 입력 | best epoch (val) | test Accuracy | test macro F1 | 오분류 |
| --- | --- | --- | --- | --- | --- |
| baseline | RGB 복제 (3ch) | 5 | 1.0000 | 1.0000 | 0/270 |
| grayscale1ch | 단일 채널 (1ch) | 10 | 0.9963 | 0.9963 | 1/270 (scratches→inclusion) |

- **해석**: 차이는 단 1장(0.37%p)으로, 단일 실행 결과만으로 유의한 우열을 주장하기 어렵다. 확인된 것은 "RGB 복제 방식이 손해를 보지 않았다"는 것뿐이며, 1채널 교체의 이득 근거는 없으므로 기본 경로를 바꾸지 않는다.
- 실행 중 발견·수정한 결함: (1) `train.py`가 `--input-channels`를 모델 빌드에 전달하지 않아 conv 불일치 크래시, (2) `evaluate.py`가 체크포인트의 이미지 모드를 무시해 평가 크래시. 둘 다 수정 후 재실행했고, 1채널 경로는 테스트로 고정했다.

## 9. 합성 훼손(corruption) 스트레스 테스트·신뢰도 보정 스캔

- 목적: 같은 데이터 분포의 이미지에 결정론적 훼손을 적용했을 때, 신뢰도 임계값이 얼마나 실패하는지 탐색.
- 방법: baseline 모델, val 270장에 **결정론적 변형**만 적용(외부 이미지 미사용, 노이즈 시드 고정). 이는 외부 OOD·도메인 일반화 평가는 아니다. 실행: `python scripts/ood_scan.py --checkpoint data/artifacts/baseline/seed-42/checkpoint.pt`

| 변형 | Accuracy | 평균 신뢰도 | 최저 신뢰도 | 0.60 미만(재검토 플래그) |
| --- | --- | --- | --- | --- |
| clean | 1.0000 | 0.9972 | 0.4995 | 1/270 |
| 노이즈 σ=15 | 0.9667 | 0.9569 | 0.2741 | 10/270 |
| 노이즈 σ=30 | 0.4667 | **0.9506** | 0.4291 | 12/270 |
| 블러 r=1 | 0.7889 | 0.9610 | 0.4628 | 6/270 |
| 블러 r=3 | 0.3815 | **0.7838** | 0.3959 | 51/270 |
| 밝기 ×0.6 | 0.9704 | 0.9545 | 0.2280 | 12/270 |
| 밝기 ×1.4 | 0.9259 | 0.9690 | 0.4968 | 11/270 |

- **핵심 발견(한계를 숨기지 않음)**: 심한 변형에서 정확도는 붕괴(노이즈 σ30 46.7%, 블러 r3 38.2%)됐지만 **평균 신뢰도는 높게 유지**(0.95, 0.78)됐다. 즉 이 모델은 분포 변이에서 **과신(overconfident)**하며, 소프트맥스 신뢰도는 여기서 신뢰할 수 있는 OOD 신호가 아니다. 임계값 0.60은 심각하게 훼손된 입력의 대부분(블러 r3 기준 270장 중 51장만)을 잡지 못한다.
- **데모 운영상 의미**: 임계값 게이트는 같은 validation 이미지에서 탐색한 보조 신호일 뿐, 훼손 입력을 거르는 운영 안전장치로는 불충분하다. 개선 과제로 남긴다: (1) 독립 calibration/holdout 분리, (2) 외부 이미지 평가, (3) 불확실성 추정.
- 이 결과로 "저신뢰도 시 재검토 안내"가 완전한 안전장치라고 주장하지 않는다. README·데모 문구도 이 한계를 반영해 갱신했다.

## 10. 확률 보정(temperature scaling) 실험

- 방법: val 270장 로짓에 대해 결정론적 격자 탐색(T=0.5~5.0)으로 val NLL을 최소화하는 T를 구하고, OOD 스캔을 T별로 재측정. 실행: `python scripts/calibrate_temperature.py`, `python scripts/ood_scan.py --temperature <T> --out <경로>`
- **val에 맞춘 보정 T는 0.5**였다(NLL 0.003564 → 0.002506). 즉, 거의 완벽한 val에서는 NLL이 **더 날카로운** 확률을 원한다.

T별 플래그 비율(0.60 미만, val 270장):

| T | clean | 노이즈 σ15 | 노이즈 σ30 | 블러 r1 | 블러 r3 | 밝기 ×0.6 | 밝기 ×1.4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 (val 피팅) | 0.4% | 1.9% | 0.7% | 1.1% | 5.6% | 1.9% | 1.9% |
| 1.0 (기본) | 0.4% | 3.7% | 4.4% | 2.2% | 18.9% | 4.4% | 4.1% |
| 2.0 | 0.4% | 11.5% | 11.9% | 8.9% | 60.7% | 9.6% | 6.7% |
| 3.0 | 1.1% | 21.9% | 25.9% | 17.0% | 70.7% | 16.3% | 11.1% |
| 5.0 | 4.8% | 40.0% | 55.9% | 39.3% | 81.9% | 31.1% | 34.8% |

- **핵심 발견**: val NLL 기준 보정은 OOD 과신을 **악화**시켰다(T=0.5에서 블러 r3 플래그 18.9%→5.6%). 반대로 T를 크게 하면 훼손 입력 플래그가 늘지만 clean 오경보도 늘어난다(T=5.0에서 clean 4.8%).
- 정확도는 T와 무관(argmax 불변)이다. T는 "얼마나 자주 재검토를 물을지"의 운영 결정일 뿐, 정확도를 바꾸지 않는다.
- **결정**: 기본 T=1.0 유지. 근거: (1) val 피팅 T는 목적(OOD 완화)과 반대 방향, (2) 목표 지향 선택(T=2.0~3.0)은 clean 오경보를 희생해야 하므로 별도 운영 요구사항이 있을 때만 검토. T별 산출물은 `ood-robustness-T*.json`에 보존.
- 교훈: "보정했다"와 "OOD에 강해졌다"는 다르다. 보정 목표(clean NLL)와 운영 목표(훼손 입력 걸러내기)가 다를 수 있음을 수치로 입증한 사례.

## 11. 입력 품질 게이트 (validation 내부 탐색 임계값)

- 방법: `scripts/quality_gate_calibration.py`로 clean·변형 val 이미지의 정량 지표(라플라시안 분산, Donoho 노이즈 추정, 평균 밝기) 분포를 측정하고 후보 임계값을 탐색했다. 임계값 선택과 표의 플래그 비율이 같은 validation set 기반이므로 독립 성능 검증은 아니다.

확정 임계값(`src/defect_cls/quality.py`): 노이즈 σ 추정 > 12.0, 밝기 < 40 또는 > 245, 선명도 플래그 **비활성화(0.0)**.

| 변형 | 게이트 플래그 비율 |
| --- | --- |
| clean | **0.4%** (1/270) |
| 노이즈 σ=15 | 3.7% |
| 노이즈 σ=30 | **99.3%** |
| 블러 r=1 / r=3 | 0.4% / 0.4% |
| 밝기 ×0.6 / ×1.4 | 5.9% / 6.7% |

- **정직한 판정**: 이 게이트는 (1) clean 오경보 0.4%로 거의 없고, (2) 심한 노이즈는 사실상 전부 걸러낸다. 그러나 **블러는 이 지표로 전혀 분리되지 않는다** — NEU 표면 텍스처는 블러 후에도 라플라시안 분산이 높아 clean과 분포가 겹친다(후보 임계값에서 blur r1/r3 플래그가 clean과 동일한 수준). 선명도 플래그는 근거 없이 남겨두면 가짜 안전감만 주므로 비활성화했다.
- 데모 연동: 품질 게이트 미달 시 예측을 표시하더라도 **확정하지 않고 '재검토 필요'로 강제 표시**한다(신뢰도 임계값과 독립 동작).
- 남는 한계: 블러·미세 변형은 신뢰도(과신)와 품질 지표 모두를 통과한다. 이 입력군의 실질적 방어는 현재 없으며, 추가 연구 과제(주파수 영역 지표, 이상 탐지형 입력 검사)로 남긴다.

## 12. 신뢰도·선택적 예측 평가 (2026-11-14 CUDA 실측)

- 목적: 포화된 Accuracy·macro F1을 보완해 **확신의 정확성(calibration), 확률 품질, 보류 시 조건부 정확도, 표본 변동**을 같은 test set에서 기록한다.
- 구현: `src/defect_cls/reliability.py` (PyTorch 비의존) + `evaluate.py`의 `compute_probabilities`/`reliability` 블록.
- 지표: ECE/MCE(10구간 기본), 다중분류 Brier, NLL, top-3 accuracy, risk-coverage, accuracy·macro F1의 percentile bootstrap 95% 구간.
- 실행: `python -m defect_cls.evaluate --checkpoint <ckpt> --device cuda` (기본 `--calibration-bins 10`, `--bootstrap-samples 2000`).
- 산출 위치: `test-metrics.json`의 `reliability` 키. 기존 키와 혼동행렬 산출물은 변경하지 않는다.
- **실행:** 공식 NEU-CLS 1,800장을 재검증해 중복 1장을 제외한 1,799장 manifest를 생성한 뒤, RTX 3070에서 baseline(seed=42, 20 epoch)을 학습하고 selected epoch 5 checkpoint로 test split 270장을 평가했다. checkpoint SHA-256은 `E8EA764B55366940A2C82D655CFFBF7F412C188FA1D67D0DCE5AE19C6F3E468A`, manifest SHA-256은 `3f579219ca729fc5cb6337b34a72e4e80b57e44ed683f3e5dbf9eaf547a2e69c`이다.
- **결과:** accuracy/macro F1/top-3는 모두 1.0000, ECE(10 bins)는 **0.003993**, MCE는 0.357797, multiclass Brier는 **0.002065**, NLL은 **0.004671**이다. 2,000회 percentile bootstrap(고정 seed=42)의 accuracy·macro F1 95% 구간은 각각 **[1.0000, 1.0000]**이다.
- **선택적 예측:** risk-coverage의 모든 보고 coverage(10/25/50/75/90/95/100%)에서 이 포화 test split의 selective accuracy는 1.0000, risk는 0.0이었다. 이는 보류 정책의 운영 안전성 증거가 아니라 쉬운 고정 benchmark에서 오류가 없었던 관측이다.
- 해석 한계: ECE를 test set에서 계산하면 독립 캘리브레이션이 아니다. bootstrap은 고정 test set의 표본 변동만 나타내며 split·seed·도메인 변동이 아니다. risk-coverage는 운영 triage 성능이 아니다.
- 상세 정의: `docs/reliability-evaluation.md`.

## 13. 2026-11-14 회귀 검증과 발견 결함

- 검증 환경: Python 3.12.10 임시 embeddable, torch 2.13.0(PyPI CPU wheel), torchvision 0.28.0, numpy 2.2.6, opencv 4.12.0.88, pillow 12.2.0, scikit-learn 1.9.0, pytest 8.4.2. CUDA·실데이터·checkpoint 없음.
- 수정 전: **90개 수집, 89 통과, 1 실패.** 실패는 `preprocess_defect_candidates`의 3×3 opening이 1픽셀 얇은 선/원 경계를 전부 지워 마스크가 0이 되는 결함이었다. 문서의 83개 표기는 실제 수와 불일치했다.
- 수정 후: **110 통과, 0 실패** (`python -m pytest -q -p no:cacheprovider --basetemp=...`, 최초 14.69s·재실행 8.95s). `compileall` 성공, `pip check` 정상, `pip install --dry-run -r requirements.txt` 해결 성공. 합성 12장·무작위 가중치 E2E `evaluate`도 exit 0으로 `reliability` 블록을 생성했다(성능 수치 아님).
- 함께 수정: (1) requirements의 numpy 2.5.2 ↔ opencv 4.12(`numpy<2.3`) 충돌 → `numpy==2.2.6`, (2) RAR/미지원 압축의 manifest 작성 후 실패 → 사전 거부, (3) ZIP 검증 실패 시 빈 추출 디렉터리 잔존 → 정리, (4) 빈 디렉터리 → 빈 manifest 생성 방지, (5) train CLI 조기 검증·죽은 parser 제거.
- **주의:** 위 110개는 1차 수정 시점의 합성 fixture·CPU 테스트다. 이후 인수인계 점검 테스트 8개를 추가해 전체 118개가 됐다. 실제 데이터 정확도·GPU 학습·벤치마크·Streamlit 부팅을 새로 측정한 결과가 아니다. 기존 1~11절의 실측 수치는 2026-09-09 기록을 그대로 보존한다.

## 14. 인수인계 상태 점검 (2026-11-14)

- `scripts/handoff_status.py`는 학습·평가·다운로드 없이 `data/raw` 이미지 수, manifest 행/누락 파일, checkpoint 수, 스크린샷 증빙, 폴더명, 문서 테스트 수를 읽고 다음 안전한 명령을 출력한다.
- 현재 판정: 공식 원본 1,800장, manifest 1,799행, baseline seed-42 checkpoint와 `test-metrics.json`이 존재한다. `training`·`reliability_measurement`는 **done**이다.
- 완료 판정: 데모 스크린샷(증빙 문서 + SHA-256 일치), 폴더명 `steel-surface-defect-classification`, 문서 테스트 수 118.
- reliability 실측값은 위 CUDA 실행으로 기록했으며, 새 checkpoint·분할·환경으로 재실행할 때는 이 절에 별도 실행일·해시를 추가한다.
- 검증: `tests/test_handoff.py` 10개, 전체 pytest **128 passed**.

## 15. 다중 seed·새 분할·입력 변형 조건 실험 (2026-12-28, 사전등록 실험)

외부 평가 피드백("`1.0000`은 단일 데이터셋·단일 분할 결과")에 대응했다. 실험 설계·기대치·seed 선택 규칙·전체 보고 서약은 학습 실행 전에 [사전등록](preregistration-multiseed-2026-12-28.md)으로 고정했다. 환경은 §12의 seed-42 학습과 동일(Python 3.12.10, torch 2.13.0+cu126, RTX 3070, deterministic algorithms on)임을 실행 전 확인했다. **실행한 5개 seed를 전부 보고하며 누락·대체 없다.**

### 15.1 조건별 결과 (test 270, 류별 45)

| 조건 | 분할 | 훈련 seed | Accuracy | macro F1 | ECE | 오분류 내역 |
|---|---|---|---|---|---|---|
| A 기준선(기존) | seed 42 | 42 | 1.0000 | 1.0000 | 0.0040 | 없음 |
| B 훈련 안정성 | seed 42 고정 | 7 | 0.9963 | 0.9963 | 0.0094 | inclusion→pitted_surface 1 |
| B | seed 42 고정 | 123 | 0.9889 | 0.9889 | 0.0078 | inclusion→pitted_surface 2, scratches→inclusion 1 |
| B | seed 42 고정 | 2026 | 0.9889 | 0.9889 | 0.0062 | inclusion→pitted_surface 2, patches→crazing 1 |
| B | seed 42 고정 | 3407 | 0.9963 | 0.9963 | 0.0035 | pitted_surface→inclusion 1 |
| C 새 분할 | **seed 7**(신규 manifest `d08fb0d2…`) | 7 | 0.9963 | 0.9963 | 0.0031 | inclusion→rolled-in_scale 1 |

- 고정 분할 5개 seed 집계(`scripts/aggregate_seed_metrics.py`, 동일 manifest SHA `3f579219…` 강제): accuracy mean **0.9941**, 표본표준편차 **0.0050**, 범위 **0.9889–1.0000** (`data/artifacts/baseline/seed-metrics-summary.json`).
- **해석: seed 42의 1.0000은 seed 간 분포의 상한 관측이지 대표값이 아니다.** 새 훈련 조건에서 최대 −1.11pp(0.9889), 새 분할 조건에서 −0.37pp(0.9963) 하락했다. clean 분할의 변동은 작지만 0이 아니며, 1.0000을 일반 성능으로 읽는 것은 이 표에서 이미 반증된다.
- **반복 관찰된 약점: `inclusion`과 `pitted_surface`의 혼동.** `inclusion`→`pitted_surface` 방향은 3/5 seed, 반대 방향은 1/5 seed에서 나타났다(양방향 합계 4/5 seed). inclusion 재현율은 최저 0.9556(45건 중 2건 누락)까지 내려간다. 단일 seed 결과에서는 보이지 않던 패턴이다.

### 15.2 입력 변형 조건의 per-class 혼동 (검증 270, seed-42 체크포인트, 결정론 변형)

`scripts/perturbation_confusion.py`(신규, §9의 `ood_scan.py` 정확도와 정합)로 측정했다. 6류 분류에서 모든 오분류는 실제 클래스의 **누락**이자 예측 클래스로의 **오경보**다.

| 변형 | Accuracy | 누락/오경보 총수 | 누락이 집중된 클래스 |
|---|---|---|---|
| clean | 1.0000 | 0/270 | — |
| noise σ15 | 0.9667 | 9/270 | pitted_surface 5, inclusion 3, scratches 1 |
| **noise σ30** | **0.4667** | **144/270** | **inclusion 44/45, rolled-in_scale 45/45, scratches 31, pitted_surface 24** |
| blur r1 | 0.7889 | 57/270 | **crazing 41/45**, rolled-in_scale 13 |
| **blur r3** | **0.3815** | **167/270** | **crazing 45/45, rolled-in_scale 45/45, pitted_surface 39, patches 35** |
| brightness 0.6 | 0.9704 | 8/270 | pitted_surface 4, patches 2 |
| brightness 1.4 | 0.9259 | 20/270 | crazing 12, pitted_surface 7 |

- **해석: 새 데이터 조건에서의 성능 하락은 주로 입력 변형 축에서 발생한다.** σ30에서 inclusion·rolled-in_scale은 사실상 전멸(누락 44/45·45/45)하고, blur r1만으로 crazing 41/45가 누락된다. 미세 균열(crazing)과 개재물(inclusion)의 시각적 특징이 blur·noise에 가장 취약하다는 것은 강재 표면 검사 운영에서 입력 품질 게이트(§11)가 왜 선행 돼야 하는지의 근거다.
- §10의 음성 결과(검증 분할에 맞춘 temperature scaling이 OOD 과신뢰를 악화)와 함께, 변형 조건의 과신뢰(σ30 평균 신뢰도 0.9506)는 보정만으로 해결되지 않는다.
- 로컬 원시 데이터: `data/artifacts/baseline/seed-42/perturbation-confusion.json`(checkpoint와 함께 Git 제외). 공개 검토용 경로·개인 환경 정보 제거본: [다중 seed·새 분할·변형별 수치와 혼동행렬](evidence/multiseed-20261228.json). `scripts/export_public_multiseed_evidence.py`로 로컬 평가 산출물에서 재생성할 수 있다.

### 15.3 평가 조건과 재현

- 데이터: NEU-CLS 1,799장(중복 1장 제외, §6). 조건 A·B는 로컬 checkpoint와 SHA가 일치하는 manifest `3f579219…`(data/processed/manifest.csv), 조건 C는 신규 manifest `d08fb0d2…`(data/processed_split7/manifest.csv, `scripts/prepare_data.py --out-dir data/processed_split7 --seed 7`로 생성). 기존 Git 커밋의 기준선 manifest SHA는 `b495dd60…`이며 이미지 경로 접두사가 달랐다. 이번 작업에서 기준선 파일을 재생성해 Git diff에 포함했으므로 기존 커밋본을 불변으로 유지했다고 주장하지 않는다.
- 프로토콜: §1과 동일(ResNet18 전이, SGD lr 0.01, 20 epochs, batch 32, 체크포인트는 검증 macro F1 최고 epoch).
- seed 선택: 7·123·2026·3407·분할 7은 성능과 무관하게 2026-12-28 사전에 임의 선정(사전등록 §2). 실패 seed 없음.
- 재현 명령:
  ```powershell
  python scripts/prepare_data.py --input data/raw/NEU-CLS --out-dir data/processed_split7 --seed 7
  python -m defect_cls.train --experiment baseline --seed 7 --device cuda   # 123, 2026, 3407 동일
  python -m defect_cls.train --experiment baseline --seed 7 --manifest data/processed_split7/manifest.csv --out-dir data/artifacts/split7 --device cuda
  python -m defect_cls.evaluate --checkpoint data/artifacts/baseline/seed-7/checkpoint.pt --device cuda
  python scripts/aggregate_seed_metrics.py --metrics data/artifacts/baseline/seed-{42,7,123,2026,3407}/test-metrics.json --out data/artifacts/baseline/seed-metrics-summary.json
  python scripts/perturbation_confusion.py --checkpoint data/artifacts/baseline/seed-42/checkpoint.pt --device cuda
  ```
- **이 절이 말하지 않는 것:** 조건 B·C는 동일 데이터셋(NEU-CLS) 안의 훈련·분할 변동이며 외부 도메인 데이터가 아니다. 조건 D는 결정론 합성 변형이며 실제 현장 영상 잡음·초점 저하의 대표성을 입증하지 않는다. bootstrap CI(각 test-metrics.json)는 고정 test split 내 변동성만 추정한다. 전체 결과를 실제 현장 성능으로 해석하지 않는다.
