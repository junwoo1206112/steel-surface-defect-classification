# 독립 6류 외부 자료 2차 적합성 점검 — 평가 전 중단

2026-12-29. [사전등록](external-six-class-next-preregistration-2026-12-29.md)의 자료 관문을 먼저 적용했다. **이미지 다운로드·체크포인트 로드·추론·외부 성능 산출은 하지 않았다.** 이 표는 공개 설명의 라벨·출처 수준 점검이며 데이터셋 자체의 라이선스·중복·표본 수 확인을 완료한 기록이 아니다.

| 후보 | 출처·라벨 확인 | 현재 6류 test 판정 |
| --- | --- | --- |
| [X-SDD / Xsteel](https://www.mdpi.com/2076-3417/12/8/3967) | 7류: inclusion, scratches, red iron sheet, iron sheet ash, 두 oxide scale 유형, finishing roll printing. NEU 6류의 crazing·patches·pitted surface 등과 일대일 대응하지 않는다. | 6류 전체 평가 불가. 겹치는 1~2류만 골라 전체 6류 일반화로 표기하지 않는다. 원본 사용권·중복은 별도 미확인. |
| [MGPO 연구의 가공 6류 이미지](https://www.mdpi.com/2076-3417/15/3/1406) | 논문 설명상 NEU 원본 영상에 형태학 처리·blur·PCA·Otsu를 적용해 만든 파생 자료다. | 수집 출처가 독립이 아니므로 외부 도메인으로 인정하지 않는다. |
| [NEU-DET 기반 6류 논문 사례](https://www.techscience.com/cmc/v82n1/59245/html) | 같은 NEU 계열 6류 자료를 나눠 학습·검증·시험한다. | 독립 수집 자료가 아니라 이번 외부 평가 대상에서 제외. |

[1차 점검](external-dataset-screening-2026-12-28.md)의 GC10-DET·Severstal·NEU-DET와 이번 후보 모두 사전등록의 **독립 출처 + 원래 6류 일대일 이미지 라벨** 관문을 통과하지 못했다. 적합 자료가 0개인 상태에서 모델을 실행하지 않으며 외부 정확도·macro F1을 공개하지 않는다. 신규 자료가 발견되면 이용권·원본 SHA·클래스별 30장·NEU 근접 중복을 먼저 검증하고 별도 잠금 커밋을 만든다.
