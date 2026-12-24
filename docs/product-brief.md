# Product brief: autotab (정형 데이터 AutoML 엔진)

작성일: 2026-12-22
근거 조사: [reports/AutoML SOTA 방법론과 구축 설계.md](../reports/AutoML%20SOTA%20방법론과%20구축%20설계.md)

## 목적
CSV(테이블) 하나와 타깃 컬럼만 주면 분류·회귀 모델을 자동으로 만들어 주는 AutoML 엔진을 직접 구현한다.
목표는 SOTA 시스템(AutoGluon 등)의 핵심 구조를 이해하고 확장 가능한 형태로 소유하는 것이다.

## 사용자 결정사항 (대화에서 확정)
- 핵심 엔진(검증 분할, 포트폴리오, k-fold OOF bagging, Caruana 앙상블, 시간 예산, HPO, stacking, refit)은 직접 구현한다.
- 개별 모델은 LightGBM / CatBoost / XGBoost / scikit-learn 라이브러리를 쓴다.
- 사용 형태: Python 라이브러리 + CLI + 웹 UI. UI 도구 선택은 위임받음 → Streamlit.
- 개발 노트북은 CPU only. GPU가 감지되면 tabular foundation model 플러그인을 켠다.
- 나중에 시계열·이미지로 넓힐 수 있게 Task / 검증 / 모델 인터페이스를 분리한다.
- 진행 중 추가 질문 없이 끝까지 진행한다.

## 범위
- 포함: 이진 분류, 다중 분류, 회귀. 수치·범주·날짜·불리언 컬럼, 결측치.
- 제외(v1): 자유 텍스트 피처, 시계열 예측, 이미지, 분산 실행, LLM 에이전트 레이어.

## 성공 기준 (검증 가능)
1. 내장 벤치마크 데이터셋에서 LightGBM 기본값 단일 모델보다 다수 데이터셋에서 테스트 점수가 같거나 높다.
2. `time_limit` 을 크게 넘지 않는다 (허용 오차: 10% + 10초).
3. 모든 모델 학습이 실패해도 예측을 반환한다 (constant predictor fallback).
4. 저장 → 로드 후 같은 예측을 낸다.
5. `pytest`, `ruff check`, `mypy` 통과.
