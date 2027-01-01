# autotab

정형(테이블) 데이터용 AutoML 엔진. CSV와 타깃 컬럼만 주면 분류·회귀 모델을 만들어 준다.

구조는 2024~2026년 조사([reports/](reports/))에서 성능 근거가 가장 강했던 조합을 따른다.

1. 타깃 없이 하는 전처리: 컬럼 타입 추론, ID 컬럼 제거, 날짜 분해, 범주 코드화
2. 검증 분할: stratified / group k-fold, 10만 행 초과 시 holdout
3. 포트폴리오: 미리 정한 순서의 모델 설정 15개 (LightGBM, CatBoost, XGBoost, 선형, RF, ExtraTrees, KNN, MLP)
4. 모든 모델을 k-fold로 bagging해서 OOF 예측 생성 (fold는 CPU 코어 수만큼 동시에 학습)
5. 남은 시간에 Optuna TPE HPO (조건부 탐색 공간)
6. 선택: L2 stacking (원본 피처 + 상위 L1 모델의 OOF 예측)
7. Caruana greedy ensemble selection (검증 최적 iteration의 가중치)
8. 선택: refit_full (bag을 전체 데이터 단일 모델로 접어 추론 가속)

모든 모델이 실패해도 constant predictor로 예측을 반환한다. GPU와 `tabicl`/`tabpfn` 패키지가 있으면 foundation model이 후보에 자동으로 추가된다(TabPFN은 비상업 라이선스라 `allow_noncommercial=True` 일 때만).

## 설치

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[ui,dev]"     # Windows
```

## Python

```python
import pandas as pd
from autotab import Predictor

train = pd.read_csv("train.csv")
p = Predictor(label="target").fit(train, time_limit=300)

p.leaderboard()            # 모델별 검증 점수, 앙상블 가중치, 학습/추론 시간
p.predict(test)            # 라벨 또는 값
p.predict_proba(test)      # 분류 확률
p.evaluate(test)           # 라벨이 있는 데이터 점수
p.save("model_dir"); Predictor.load("model_dir")
```

주요 옵션: `eval_metric`(accuracy, balanced_accuracy, f1, roc_auc, log_loss, rmse, mae, r2), `num_folds`, `groups`, `hpo`, `stacking`, `refit_full`, `infer_limit`(행당 추론 초 상한), `excluded_families`, `portfolio`, `use_gpu_models`.

## CLI

```bash
autotab fit train.csv --label target --out model_dir --time-limit 300 [--stacking] [--refit-full]
autotab predict model_dir test.csv --out preds.csv [--proba]
autotab leaderboard model_dir
```

## 웹 UI

```bash
streamlit run app/streamlit_app.py
```

CSV 업로드 → 타깃·지표·시간 선택 → 학습 진행 상황 실시간 표 → 리더보드·앙상블 가중치·피처 처리 확인 → 예측 CSV와 모델 파일 다운로드.

## 벤치마크

OpenML 데이터셋 60개 × seed 3, 시간 예산 60초, 6코어 데스크톱(i5-10400F, CPU만 사용)에서 AutoGluon 1.6.4(medium_quality, 기본값), FLAML 2.8과 비교했다. 오류 지표는 1−AUC, log_loss, RMSE. 엔진을 만들 때 쓴 20개(dev)와 나중에 추가한 40개(holdout)를 나눠서 적는다.

| autotab 대비 | holdout 승-패 | holdout 오류비 중앙값 | holdout p | dev 승-패 | dev 오류비 중앙값 | dev p |
|---|---|---|---|---|---|---|
| AutoGluon medium_quality | 28-12 | 0.981 | 0.23 / 0.015 | 11-9 | 0.997 | 0.25 / 0.96 |
| FLAML | 35-5 | 0.947 | <0.001 / <0.001 | 18-2 | 0.939 | <0.001 / 0.002 |
| LightGBM 기본값 1개 | 38-2 | 0.875 | <0.001 / <0.001 | 20-0 | 0.843 | <0.001 / <0.001 |

오류비 < 1 이면 autotab의 오류가 낮다. p는 Wilcoxon 검정이고, 앞은 오류의 원래 단위로, 뒤는 단위 영향을 없앤 오류비로 계산한 값이다.

- **AutoGluon medium과는 대체로 비슷하다.** holdout에서 이기는 데이터셋은 더 많지만 폭이 작고, 유의성은 검정 방식에 따라 갈린다. holdout 이진 분류는 15-1로 앞서지만 dev 이진 분류는 4-4이고, holdout 다중 분류는 5-7로 약간 밀린다.
- **기계에 따라 결과가 달라진다.** 앞서 4코어 노트북에서는 holdout 35-5였지만, 더 빠른 CPU에서 AutoGluon의 신경망까지 포함해 돌리자 격차가 크게 줄었다.
- **5분 예산**에서는 AutoGluon medium에 holdout 31-9(오류비 중앙값 0.974), dev 11-9였다. 다만 medium은 보통 1분 안에 끝나 5분을 다 쓰지 않는다. 시간을 끝까지 쓰는 best_quality와는 비교하지 않았다.
- 위 결과에는 이후에 넣은 다중 분류 확률 보정이 들어 있지 않다.
- 데이터는 최대 2만 행이다. 5분을 넘는 예산이나 더 큰 데이터에서의 순위는 측정하지 않았다.

자세한 결과와 과정은 [reports/autotab 검증과 개선 결과.md](reports/autotab%20검증과%20개선%20결과.md).

재현 (`pip install -e ".[bench]"`, AutoGluon과 FLAML은 각자 별도 venv에 설치해 실행):

```bash
cd benchmarks
python prepare.py                                   # OpenML 다운로드 + 고정 train/test 분할
python run_autotab.py --system autotab              # autotab / autotab_stack / autotab_meta / lgbm_default
<ag-venv>/python run_autogluon.py --preset medium_quality
<flaml-venv>/python run_flaml.py
python score.py --systems autotab,autogluon_medium,flaml --reference autotab
python ablation.py --name ablation_NEW                 # 구성요소 기여도 (저장된 모델별 예측으로 재계산)
python zoo.py && python build_portfolio.py           # 설정 평가 행렬 → 학습 포트폴리오
```

결과는 `benchmarks/results/summary/` 에 마크다운과 CSV로 남는다. 실행은 이어서 돌릴 수 있고(끝난 실행은 건너뜀), 벤치마크 중에는 다른 CPU 작업을 돌리지 않아야 한다. `run_benchmark.py` 는 초기 버전의 간단한 비교 스크립트다.

## 확장

- 새 모델: `BaseModel` 을 상속해 `_fit` / `_predict` 를 구현하고 `@register_model` 로 등록
- 포트폴리오 재학습: `fit(path=...)` 로 쌓인 `run/trials.jsonl` 과 OOF 기록을 데이터셋 × 설정 점수표로 모아 `build_greedy_portfolio` 에 넣는다
- 시계열·이미지: `Task`(지표·예측 형태)와 `make_splits`(분할, OOF mask)를 새로 구현하는 지점이 확장 포인트다

## 알려진 한계

- 자유 텍스트 컬럼은 범주로만 처리한다.
- 기본 포트폴리오는 수작업 순서다. 벤치마크 데이터셋으로 메타학습한 포트폴리오를 leave-one-dataset-out으로 두 번 시험했지만 더 낫지 않았다(20개로 9-11, 60개로 24-36).
- 60초 예산에서는 HPO가 도움이 되지 않았다(데스크톱 60개에서 HPO 있는 쪽 기준 17승 12패 31동점, p=0.57. 180회 중 94회는 HPO가 한 번도 실행되지 않음). 5분 예산에서도 전체로는 효과가 확인되지 않았다(36승 20패 4동점, p=0.17). 회귀와 다중 분류에서는 작게 도움이 됐다.
- L2 stacking에는 stacked-overfitting 자동 검사(DyStack)가 없다. 60초 예산에서 stacking은 효과가 없었다(노트북, dev 20개에서 9승 1무 10패, p=0.81). 기본값이 꺼져 있다.
- holdout 검증(10만 행 초과 시 자동)에서는 학습 행에 OOF가 없어서 stacking을 건너뛴다.
- 선형·KNN은 학습 도중 deadline을 확인하지 않는다. 시간 준수는 2만 행 이하에서만 측정했다(60초 예산에 6코어 데스크톱 최대 60.2초. forest 수정 전 4코어 노트북에서는 최대 110초까지 넘긴 실행이 있었다).
- GBDT가 early stopping 전에 deadline으로 멈추면 그 시점까지의 트리를 모두 쓴다.
- MLP는 epoch 사이에만 deadline을 확인하므로 epoch 하나만큼 넘길 수 있다(큰 데이터·큰 망에서 수 초). 이 확인은 sklearn 내부 메서드(`_update_no_improvement_count`)에 기대며 sklearn 1.9에서 확인했다. 메서드가 없으면 import 시 경고를 낸다.
- fold의 검증 행을 early stopping에도 쓴다(AutoGluon과 같은 방식). 벤치마크 60개에서 체계적인 낙관 편향은 관찰되지 않았지만, 일부 데이터셋에서는 검증 AUC가 test보다 0.03~0.05 높았다.
- Foundation model 플러그인은 GPU 환경에서 실제 가중치로 검증하지 못했다.

## 라이선스

MIT. [LICENSE](LICENSE) 참고.
