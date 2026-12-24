# autotab 엔진 아키텍처

- 기능: 정형 데이터 AutoML 엔진 (라이브러리 + CLI + 웹 UI)
- 작성일: 2026-12-22
- 관련 brief: [docs/product-brief.md](../product-brief.md)
- 근거: [reports/AutoML SOTA 방법론과 구축 설계.md](../../reports/AutoML%20SOTA%20방법론과%20구축%20설계.md)

## 전체 흐름

```
Predictor.fit(df, label, time_limit)
  ├─ Task.infer            문제 유형·metric 결정
  ├─ FeaturePreprocessor   타입 추론, ID 컬럼 제거, 날짜 분해, 범주 코드화 (타깃 미사용)
  ├─ make_splits           stratified / group / kfold / holdout, 클래스 누락 방지
  ├─ Trainer
  │   ├─ DummyModel (항상 먼저, fallback)
  │   ├─ portfolio 순회 → BaggedModel(k-fold) → OOF 예측 → RunHistory 기록
  │   ├─ (남은 예산) Optuna TPE HPO → BaggedModel
  │   ├─ (선택) L2 stacking: 원본 X + L1 OOF
  │   └─ GES (Caruana, 검증 최적 iteration 반환)
  └─ (선택) refit_full: 앙상블 멤버를 전체 데이터로 재학습
Predictor.predict / predict_proba / leaderboard / save / load
```

## 결정 1. 앙상블과 검증 구조

| 옵션 | trade-off |
|---|---|
| A. holdout 하나로 모델 선택 + 단일 최고 모델 | 가장 빠름. TabArena에서 holdout 선택은 모든 모델을 과소평가하고 편향됨 |
| B. k-fold bagging + OOF + Caruana GES | 학습 비용 k배. AutoGluon·TabRepo의 핵심 근거 구조 |
| C. B + 다층 stacking 기본 활성 | 성능 상한은 높지만 stacked overfitting 위험, 구현 복잡 |

**추천: B를 기본, L2 stacking은 opt-in.** OOF는 `(oof, mask)` 로 관리해서 holdout·time split도 같은 코드로 처리한다.
리스크: 큰 데이터에서 k배 비용 → 행 수 기반 정책(10만 행 초과 시 holdout)으로 완화.

## 결정 2. 모델 후보 선택 방식 (포트폴리오 vs HPO)

| 옵션 | trade-off |
|---|---|
| A. 처음부터 Optuna로 CASH 탐색 | 구현 단순. 짧은 예산에서 포트폴리오보다 약함 (auto-sklearn 2.0, TabRepo) |
| B. 고정 순서 포트폴리오만 | anytime 동작, 빠름. 데이터 특화 튜닝 없음 |
| C. 포트폴리오 먼저, 남은 예산에 패밀리별 TPE HPO | 두 장점 결합 |

**추천: C.** 포트폴리오는 공개 TabRepo 행렬을 우리 래퍼에 정확히 매핑할 수 없으므로(보고서 "확인 못함") v1은 **수작업 정렬 포트폴리오**(싼 것 → 비싼 것)로 시작하고, `RunHistory` 의 OOF 기록으로 **greedy 포트폴리오 빌더**를 돌려 갱신할 수 있게 한다.
리스크: 수작업 포트폴리오의 품질. 벤치마크 스크립트로 확인.

## 결정 3. 모델 인터페이스와 전처리 위치

| 옵션 | trade-off |
|---|---|
| A. 전역 전처리 하나를 모든 모델에 공유 | 단순. 선형/KNN에는 스케일·원핫 필요, 트리에는 불필요 → 성능 손해 |
| B. 타깃 없는 전역 전처리 + 모델별 전처리는 fold 안에서 | AutoGluon 2-층 방식. 누수 없음 |

**추천: B.** `BaseModel.fit()` 이 시간 검사 후 `_fit()` 호출(템플릿 메서드). 모델은 `capabilities`(problem types, max_rows, requires_gpu, license)를 가진다. 확률 출력은 전체 클래스 순서에 맞춰 정렬한다(fold에 클래스가 빠져도 안전).

## 결정 4. 시간 예산 관리

| 옵션 | trade-off |
|---|---|
| A. 모델마다 고정 시간 할당 | 예측 가능. 빠른 모델의 시간을 낭비 |
| B. 공유 예산 + 첫 fold 소요시간으로 전체 비용 예측 + 초과 예상 시 중단 + GBDT 반복 단위 시간 콜백 | 예산 준수가 정확함 |

**추천: B.** 앙상블·refit용으로 예산의 일부를 남긴다. 각 GBDT는 반복마다 deadline을 확인하는 콜백을 받는다.
리스크: CatBoost 콜백 지원은 버전 의존 → 테스트로 확인.

## 결정 5. 확장 인터페이스 (시계열·이미지)

| 옵션 | trade-off |
|---|---|
| A. tabular 전용으로 빠르게 | 이후 확장 시 재작성 |
| B. `Task` 가 metric·예측 형태를, `make_splits` 가 분할을 제공하고 엔진은 "config → fold fit → 예측 배열 → score" 만 안다 | 약간의 추상화 비용 |

**추천: B, 단 구현은 tabular만.** 시계열 split은 `(oof, mask)` 구조로 나중에 추가 가능. 이미지 검출은 출력이 박스라 GES 재사용 불가 → 인터페이스만 열어 두고 억지 일반화하지 않는다.

## 결정 6. UI·저장·FM 플러그인

| 항목 | 옵션 | 추천 |
|---|---|---|
| UI | Streamlit / Gradio / FastAPI+React | **Streamlit**: Python만으로 표·차트·업로드. 엔진은 `Predictor` API만 호출 |
| 저장 | pickle(joblib) / ONNX | **joblib + format_version 필드**. ONNX는 모델별 변환 이슈로 제외 |
| FM | 기본 포함 / 플러그인 | **플러그인**: torch CUDA 감지 + 패키지 설치 시에만 등록. 기본은 BSD-3 TabICL, TabPFN은 `allow_noncommercial=True` 일 때만 |

리스크: FM 플러그인은 이 노트북(CPU, torch 없음)에서 실제 모델로 검증할 수 없음 → 등록·skip 로직만 단위 테스트하고, 실모델 검증은 미완으로 명시.

## 패키지 구조

```
src/autotab/
  __init__.py      Predictor export
  predictor.py     공개 API
  task.py          Task, 문제 유형 추론
  metrics.py       metric 레지스트리 (score는 항상 높을수록 좋게)
  data.py          FeaturePreprocessor
  validation.py    make_splits
  budget.py        TimeBudget
  bagging.py       BaggedModel (k-fold, OOF, refit)
  ensemble.py      Caruana GES
  portfolio.py     기본 포트폴리오 + greedy 빌더
  search.py        Optuna HPO
  trainer.py       오케스트레이터 (+ L2 stacking)
  store.py         RunHistory
  hardware.py      GPU 감지
  cli.py           autotab fit / predict / leaderboard
  models/ base.py registry.py gbdt.py sklearn_models.py dummy.py fm.py
app/streamlit_app.py
benchmarks/run_benchmark.py
tests/
```

## Open questions
사용자가 질문 없이 진행하라고 했으므로 아래는 기본값으로 정하고 진행한다.
- 기본 metric: 이진 `roc_auc`, 다중 `log_loss`, 회귀 `rmse` (인자로 변경 가능).
- 자유 텍스트 컬럼: v1은 고유값이 많은 문자열 컬럼을 범주로 처리하되 행마다 고유하면 ID로 보고 제거.
- 패키지 이름: `autotab` (로컬 전용, PyPI 배포 계획 없음).

## 검증 후 변경 (2026-12-23)

OpenML 20개 × seed 3, 60초 예산 벤치마크와 ablation 결과로 바꾼 결정이다. 근거는 [reports/autotab 검증과 개선 결과.md](../../reports/autotab%20검증과%20개선%20결과.md).

| 결정 | 변경 | 근거 |
|---|---|---|
| 4. 시간 예산 관리 | fold를 CPU 수만큼 스레드로 동시에 학습(모델당 스레드 = CPU ÷ 동시 fold 수, BLAS도 제한). 남은 fold에 최소 시작 시간 보장. GES에도 마감 적용. MLP는 epoch마다 마감 확인 | v1은 60초에 모델 5.7개만 학습돼 덜 학습된 GBDT가 LightGBM 기본값에 졌다. 수정 후 14.9개, 최대 60.7초 |
| 3. 모델 기본값 | CatBoost `one_hot_max_size=10` | 범주형 데이터에서 CTR 계산 때문에 50배 느림 |
| 1. 앙상블 | 다른 모델이 있으면 Dummy를 GES 후보에서 제외 | AUC 동점에서 Dummy가 선택돼 `predict()`가 다수 클래스만 반환 |
| 2. 포트폴리오 vs HPO | 유지(수작업 포트폴리오, HPO 켜짐, stacking 꺼짐) | 메타학습 포트폴리오 9-11, HPO 효과 없음(1-5, p=0.075), stacking 9승 1무 10패(p=0.81). 모두 유의하지 않아 기본값 변경 근거가 부족 |
