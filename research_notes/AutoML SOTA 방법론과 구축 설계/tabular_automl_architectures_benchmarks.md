# Tabular AutoML 내부 구조와 벤치마크 (2024–2026 기준)

> 작성일 2026-12-22. 1차 출처(arXiv/JMLR 원문, 공식 문서, 릴리스 노트) 위주. 2024년 이전 사실은 [older]로 표시.
> 이해상충 주의: TabRepo·TabArena 저자 중 상당수가 AutoGluon 개발자이고, TabArena 논문은 F. Hutter의 PriorLabs(TabPFN 개발사) 관련성도 스스로 밝힌다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791). AutoGluon 릴리스 노트의 승률 주장은 자체 보고다.

## Q1. AutoGluon-Tabular 파이프라인은 정확히 어떻게 동작하나?

### Takeaway
AutoGluon은 HPO 대신 "고정 순서의 모델 포트폴리오 → k-fold bagging(OOF 예측) → 원본 피처+하위층 예측을 입력으로 하는 다층 stacking → Caruana greedy weighted ensemble"으로 시간을 쓴다. 1.0부터는 TabRepo에서 메타학습한 약 100개 config의 zeroshot 포트폴리오가 기본이고, 1.1 이후 dynamic stacking(DyStack)이 stacked overfitting을 감지해 stacking 여부를 결정한다. 1.4~1.6에서는 TabArena 기반 포트폴리오와 tabular foundation model(TabPFNv2/2.5/3, TabICL, Mitra 등)을 쓰는 `extreme` 프리셋이 가장 큰 성능 향상을 가져왔다.

### Cited Findings
**기본 구조 (2020 논문, [older])**
- 입력: raw CSV. 전처리는 두 층으로 나뉜다. 모든 모델에 공통인 model-agnostic 전처리(컬럼 타입 추론: 수치/범주/텍스트/날짜 등. 고유 문자열 비율이 높고 공백이 3개 넘는 컬럼은 텍스트로 본다)와 모델별 전처리. 결측 범주는 별도 카테고리로 처리하고, 테스트 시점의 미지 범주도 처리한다 — [AutoGluon-Tabular 2020](https://arxiv.org/abs/2003.06505)
- 모델은 "bespoke set of models in a predefined order"로 학습한다(NN, LightGBM, CatBoost, RF, ExtraTrees, kNN 등). 전용 NN은 범주형마다 embedding을 두고 3-layer feedforward에 linear skip-connection을 붙인 구조다 — [AutoGluon-Tabular 2020](https://arxiv.org/abs/2003.06505)
- 다층 stack ensembling: 1층 base model들의 출력을 concat해 다음 층으로 넘긴다. stacker는 **같은 모델 타입·같은 하이퍼파라미터**를 재사용해 두 번째 CASH 문제를 피한다. stacker 입력은 "원본 피처 + 하위층 예측"이다(skip connection). 마지막 층은 Caruana ensemble selection으로 가중 결합한다 — [AutoGluon-Tabular 2020](https://arxiv.org/abs/2003.06505)
- Repeated k-fold bagging: 모든 층의 모든 모델을 k-fold로 bagging한다(라벨 기준 stratify). 상위층은 하위층의 **OOF 예측으로만** 학습한다. in-sample 예측으로 학습하면 과적합이 증폭되고 테스트 시 covariate shift가 생기기 때문이다. OOF도 early stopping 등을 통해 미세하게 과적합될 수 있어서, 시간이 남으면 k-fold를 n번 반복(다른 분할)해 이를 완화한다 — [AutoGluon-Tabular 2020](https://arxiv.org/abs/2003.06505)
- 모델은 병렬이 아니라 순차로 학습한다. 병렬 학습이 큰 데이터에서 OOM을 많이 일으키기 때문이다(2020 당시 설계) — [AutoGluon-Tabular 2020](https://arxiv.org/abs/2003.06505)
- 공식 문서 설명: 학습되는 총 모델 수는 M x N x K + 1(+1은 meta-model). 최종 weighted ensemble은 이전 모든 층에 skip connection으로 연결된다. OOF 예측이 "the most critical component to making stack ensembling work"다. 추론 때는 bag 예측을 평균한다. 프리셋이 "the order in which models should be trained to maximize the use of training time"까지 정한다 — [AutoGluon how-it-works](https://auto.gluon.ai/dev/_sources/tutorials/tabular/how-it-works.md.txt)
- AMLB 논문의 외부 설명: best_quality는 3층(L1 다양한 모델 → L2 같은 타입의 stacker, 원본+L1 예측 입력 → L3 Caruana 앙상블)이다. 시간 제약에 맞추려고 iterative 알고리즘을 조기 종료하거나 일부 모델을 건너뛴다. 시간이 남으면 같은 config를 다른 data split으로 추가 학습한다(repeated bagging) — [AMLB JMLR 2024](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)

**프리셋과 주요 파라미터 (현재 공식 API 문서)**
- `best_quality`: auto-stacking + dynamic stacking + zeroshot 하이퍼파라미터. 정확도 우선이고 추론 시간·디스크는 거의 고려하지 않는다 — [TabularPredictor.fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- `high_quality`: 같은 stacking이지만 full data로 refit하고 bag fold를 저장하지 않는다. best 대비 추론 약 8배 빠르고 디스크도 약 8배 작다. `good_quality`: light 하이퍼파라미터, high 대비 다시 약 4배 빠르다. `medium_quality`(기본): auto-stack 없음, good보다 학습 약 20배 빠르다 — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- `hyperparameters='zeroshot'`: "TabRepo의 200개 데이터셋 앙상블 시뮬레이션"으로 학습한 약 100개 모델 포트폴리오. best/high_quality가 사용한다 — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- `num_bag_folds`: 권장 5–10이고 10 초과는 수익이 체감한다. `num_bag_sets`: k-fold 반복 횟수, 기본 1. `num_stack_levels`: 권장 1, bag fold 2 이상 필요. `auto_stack`: 데이터에 따라 bagging/stacking을 자동 설정하며 학습 시간이 최대 20배 늘 수 있다 — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- `holdout_frac`(bagging을 쓰지 않을 때): 행 수에 따라 2,500행이면 0.2, 250,000행이면 0.01로 줄어든다. HPO를 켜면 2배(최대 0.2) — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- **Dynamic stacking (DyStack)**: stacking을 켠 경우 먼저 "stacking이 overfitting을 일으키는지"를 검사하고, 문제가 없을 때만 정상적으로 stacking해서 fit한다. 기본적으로 time limit의 1/4을 검출에 쓴다. `ds_args` 기본값은 `detection_time_frac=1/4`, `validation_procedure='holdout'|'cv'`, `holdout_frac=1/9`, `n_folds=2`, `n_repeats=1` — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html). 2차 출처로 보면, 데이터 부분집합에 AutoGluon 사본을 fit하고 holdout으로 stacked overfitting을 감지해 `num_stack_levels`를 정한다 — [Velog 대회 후기(2차)](https://velog.io/@dlsdud9098/악성-URL-분류-AI-경진대회-2)
- `refit_full`: bagged ensemble을 전체 데이터로 학습한 단일 모델로 접는다. 정확도는 약간 떨어지지만 추론이 10–200배 빨라지고, 소요 시간은 원래 fit의 약 10%다. `infer_limit`: 행당 추론 시간 상한을 넘는 모델은 fit 단계에서 제외한다 — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- AMLB에서 high_quality는 search 후에 refit을 하므로 시간 초과가 설계상 발생한다. 그래서 AMLB는 이 프리셋에 time limit을 10% 줄여서 전달했다 — [AMLB JMLR 2024](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- `calibrate_decision_threshold='auto'`: binary 분류에서 F1, balanced accuracy 같은 class 예측 metric에 맞춰 fit 후 threshold를 조정한다. `fit_strategy='parallel'`: Ray로 모델 병렬 학습, experimental — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)

**버전별 변화 (릴리스 노트, 자체 주장)**
- 1.0: TabRepo의 학습된 포트폴리오를 기본값으로 채택해 수작업 기본 config를 대체했다. 2023 AMLB에서 다음 최고 시스템 대비 승률 67% — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- 1.2: `experimental_quality` 추가(4시간·64 CPU에서 best_quality 대비 승률 70%, 16코어/64GB 이상 권장, parallel fit 기본). TabPFNMix 추가. `num_bag_sets=1`이 기본, `delay_bag_sets=False`. EnsembleSelection fit 2배 이상 빨라짐. stacker max_models 로직 수정으로 추론 3배 빨라짐. 1.1 대비 승률 70% — [AutoGluon whats_new](https://auto.gluon.ai/stable/whats_new/index.html)
- 1.3: AutoML Benchmark 2025 결과로 Nemenyi 검정에서 모든 시스템보다 유의하게 우수하고, 5분 예산 AutoGluon이 1시간 예산의 모든 시스템보다 낫다고 주장. best/high 프리셋은 5분 초과 예산에서 실패 0건. `presets="high", infer_limit=0.0001`이면 초당 10,000 샘플 이상 — [whats_new](https://auto.gluon.ai/stable/whats_new/index.html)
- 1.4: `extreme` 프리셋을 "패키지 역사상 단일 최대 성능 향상"이라고 소개. 메타학습한 TabArena 포트폴리오를 쓰고 30,000 샘플 이하 데이터에만 적용한다. 1만 샘플 미만에서 1.3 best_quality 대비 승률 88%, TabArena Elo +290. TabPFNv2, TabICL, TabM, RealMLP, Mitra(합성 데이터로만 사전학습) 추가. KNN을 best/high에서 제거("did not generally improve results") — [whats_new](https://auto.gluon.ai/stable/whats_new/index.html)
- 1.5: `extreme`이 크기별 포트폴리오 대신 "single fixed portfolio for all datasets"로 바뀜. 1.4 extreme 대비 TabArena Elo +60, 승률 70%, 상대오차 2.8% 감소. RealTabPFN-2.5(비상업), TabDPT, TabPrep-LightGBM, EBM 추가 — [whats_new](https://auto.gluon.ai/stable/whats_new/index.html)
- 1.6: `extreme`을 "GPU가 있을 때 권장"으로 명시. 상업용 무료 foundation model을 쓰고 10만 행 이하에서 best_quality보다 낫다. `noncommercial` 프리셋(TabPFN-3 포함)은 TabArena 신규 SOTA라고 주장. Nori, TabPFN-3, TabDPT-Turbo, TabPFN-2.6, TabICLv2 추가. 1.5 extreme 대비 승률 67%, 학습 27배·추론 4배 빠름 — [whats_new](https://auto.gluon.ai/stable/whats_new/index.html); [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)

### Inferences
- AutoGluon의 성능 원천은 탐색 알고리즘이 아니라 (1) 좋은 사전 포트폴리오, (2) OOF 기반 bagging/stacking, (3) Caruana 앙상블의 조합이다. 자체 AutoML을 만들 때는 이 세 가지를 HPO보다 먼저 구현하는 것이 비용 대비 효과가 크다.
- 정확도와 추론 비용의 trade-off를 프리셋으로 분리한다(best: bag 유지 / high: refit / infer_limit). 운영을 고려하면 refit_full과 infer_limit 같은 사후 압축 단계를 처음부터 설계에 넣어야 한다.
- 2025–2026 흐름은 "GPU가 있으면 foundation model 포함 포트폴리오"다. 다만 라이선스(TabPFN-2.5/3 비상업)가 실무 설계 변수가 된다.

### Gaps
- DyStack의 정확한 판정 규칙(어떤 지표 차이로 stacking on/off를 정하는지)과 별도 논문 존재 여부: 확인 못함. 공식 문서의 파라미터 설명과 2차 블로그만 확인했다.
- Distillation(`distill()`) 현재 지원 상태와 메커니즘: 이번 조사에서 확인 못함.
- 각 릴리스 날짜: 확인 못함. 릴리스 노트 페이지에는 기여 기간만 있었다(1.4 개발 2025-05~07, 1.5 2025-07~12, 1.6은 2025-12 이후).
- zeroshot 포트폴리오의 정확한 모델 구성과 순서: 확인 못함(약 100개라는 사실만 확인).

## Q2. FLAML: CFO / BlendSearch, cost-frugal search, estimator 선택, zero-shot

### Takeaway
FLAML은 앙상블과 메타러닝 없이(1차 설계), 학습기별 "개선까지의 추정 비용(ECI)"으로 다음에 시도할 learner를 확률적으로 고르고, learner 안에서는 저비용 config에서 출발하는 randomized direct search(CFO)로 HPO를 한다. 샘플 크기와 resampling(CV/holdout)도 비용 변수로 함께 결정한다. zero-shot(flaml.default)은 오프라인으로 여러 task에서 mining한 소형 포트폴리오와 선택 전략으로, 온라인에서는 모델 하나만 학습한다.

### Cited Findings
- 한 trial의 비용은 learner, 하이퍼파라미터 일부, 학습 샘플 크기 s, resampling 전략 r ∈ {cv, holdout}이 함께 결정한다. FLAML은 이 변수들을 반복적으로 결정하고, 순서는 {l} → {h, s}다 — [FLAML MLSys 2021](https://arxiv.org/abs/1911.04706) [older]
- ECI(Estimated Cost for Improvement): learner별로 ECI1(현재 오차를 개선하는 데 드는 추정 비용, 최근 두 번의 개선에 쓴 비용 기반)과 ECI2(현재 config 비용의 c배, 구현상 2배)를 둔다. 현재 최고 learner면 ECI = min(ECI1, ECI2)이고, 그렇지 않으면 최고 오차에 도달하는 데 필요한 비용을 외삽한다. learner는 ECI가 가장 낮은 것을 고르지 않고 **ECI^-1에 비례하는 확률로 샘플링**한다(추정이 부정확하기 때문). 기대 ECI는 조화평균이 된다 — [FLAML](https://arxiv.org/abs/1911.04706)
- learner 내부 HPO는 randomized direct search, 샘플 크기는 ECI 기반으로 선택한다. CV는 holdout보다 약 (k-1)배 비싸다고 분석한다 — [FLAML](https://arxiv.org/abs/1911.04706)
- CFO(Cost-Frugal Optimization): 하이퍼파라미터에 따라 학습 비용 g(x)가 크게 달라지는 점을 명시적으로 다루는 randomized direct-search HPO다. 수렴률 O(√d/√K)와 총비용 근사 보장을 증명했다 — [CFO, AAAI 2021](https://arxiv.org/abs/2005.01571) [older]
- AMLB의 설명: FLAML은 XGBoost, CatBoost, LightGBM과 일부 sklearn 알고리즘을 대상으로 한다. 학습기를 고른 뒤 이전 점 주변 단위 구에서 새 config를 샘플링하고, 개선되면 그 방향으로, 아니면 반대 방향으로 이동한다. 짧은 예산용으로 설계됐다 — [AMLB JMLR 2024](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- AMLB에서 FLAML은 추론 속도가 매우 빨랐다. 저자들은 cost-frugal 최적화가 추론 시간도 간접적으로 고려하기 때문(시간 추정에 포함)이라고 추정한다 — [AMLB](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- Zero-shot AutoML: 다양한 학습 task에 오프라인 AutoML을 돌려 mining하고, 소형 config 포트폴리오와 새 task용 선택 전략을 학습한다. 온라인에서는 선택된 모델 하나만 학습한다. 62개 분류/회귀 데이터셋에서 SOTA 대비 개선을 보고했고, 기존 AutoML의 warm-start로도 효과가 있었다. 수작업 default보다 나은 data-dependent default를 제공한다 — [Kayali & Wang 2022](https://arxiv.org/abs/2202.09927) [older]
- TabRepo 4시간 비교에서 FLAML의 정규화 오차는 0.513으로 AutoGluon 0.389, auto-sklearn2 0.455보다 나빴다 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)

### Inferences
- FLAML은 "정확도 최상"보다 "짧은 예산과 저추론비용"의 Pareto 지점을 노린다. 자체 시스템의 저예산 모드나 단일 모델 모드 설계에 ECI 기반 learner 스케줄링을 참고할 수 있다.
- 저예산에서는 학습 비용이 큰 config를 늦게 시도하는 cost-aware 탐색이 중요하다.

### Gaps
- BlendSearch(CFO와 BO 혼합, ICLR 2021) 원문은 이번에 확보하지 못했다. 세부 메커니즘(로컬 CFO 스레드와 전역 BO 스레드 우선순위 규칙)은 확인 못함.
- flaml.default의 현재 구현(어떤 meta-feature로 config를 고르는지): 확인 못함(논문 수준에서만 확인).
- 2024–2026 FLAML 개발 동향(유지보수 상태): 확인 못함.

## Q3. auto-sklearn 2.0: 포트폴리오 warm start, policy selection, Caruana 앙상블

### Takeaway
auto-sklearn 2.0(JMLR 2022)은 meta-feature 기반 warm start를 "data-agnostic greedy 포트폴리오(|P|=32)"로 바꿨다. 검색 공간은 iterative 알고리즘만으로 줄였고(전처리 대부분 제거), successive halving과 holdout/CV 조합 중 어떤 policy를 쓸지를 #행·#피처 두 메타피처만 쓰는 pairwise RF selector로 고른다. 1.0 대비 상대오차를 10분 예산에서 78%, 60분에서 65% 줄였다.

### Cited Findings
- 포트폴리오는 오프라인에서 greedy로 구성한다. 각 단계마다 기존 포트폴리오와 합쳤을 때 메타데이터셋 평균 오차를 가장 줄이는 파이프라인을 추가한다. 이 문제는 sensor placement와 동치이고 submodular이므로 greedy가 최적 포트폴리오 대비 (1-1/e) 이상, 즉 63% 이상의 gap을 닫는다는 보장이 있다(최적 문제는 NP-hard) — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074) [older]
- meta-feature를 버린 이유: 계산이 오래 걸리고(경진대회에서 시간 초과), 시스템이 복잡해지며, 범주형·결측에 정의되지 않는 것이 많고, 어떤 meta-feature가 좋은지 불명확하다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- 포트폴리오 크기 |P|=32는 SH 두 바퀴를 돌 수 있도록 정했다. 10분과 60분 예산별로 포트폴리오를 따로 최적화한다(예산을 인지하는 포트폴리오) — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- Successive Halving: 여러 파이프라인을 최소 budget(반복 수)으로 학습한 뒤 상위 1/η만 남기고 budget을 η배로 늘린다. BO(SMAC 기반)가 새 파이프라인을 제안하는 BOHB식 결합이다. Hyperband 대신 SH만 쓰는 이유는 초저예산에서 더 공격적이기 때문이다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- 검색 공간: ExtraTrees, RF, histogram GBM, passive-aggressive/SGD 선형 모델, MLP 같은 iterative 알고리즘만 쓰고 feature preprocessing은 없다. 2, 4, 8… 반복마다 부분 학습 모델을 디스크에 저장해 시간·메모리 초과 시에도 예측을 보장한다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- Policy selector: policy는 {holdout, 3/5/10-fold CV} × {full budget, SH} 조합이다. 정책 쌍마다 "A가 B보다 나은가"를 예측하는 RF를 학습하고 투표로 고른다. meta-feature는 **데이터 포인트 수와 피처 수 두 개뿐**이다. 메타데이터셋 분포 밖(지배되지 않는) 데이터면 가장 저렴한 holdout+SH로 fallback한다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- 결과: 메타학습 208개, 평가 39개 데이터셋. 1.0 대비 상대오차 78%(10분)/65%(60분) 감소, 즉 4.5배/3배. 10분짜리 2.0이 1시간짜리 1.0보다 낫다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- 최종 모델은 Caruana ensemble selection으로 만든다. auto-sklearn 구현은 원 알고리즘의 "검증 성능이 가장 좋은 iteration의 앙상블 반환" 줄을 생략해서, 최종 앙상블이 검증 최적이 아닐 수 있다(AutoGluon은 원 정의대로 구현) — [Q(D)O-ES](https://arxiv.org/abs/2307.08364)
- AMLB(2023 결과)는 auto-sklearn 2가 회귀를 지원하지 않고 메타학습 때문에 "clean" 평가가 불가능해 CD 다이어그램에서 제외했다 — [AMLB](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf). TabRepo 4시간 비교에서는 정규화 오차 0.455로 AutoGluon(0.389) 다음이었다 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- AMLB에 쓰인 auto-sklearn 버전은 0.15.0이고, 2024-04-02 기준 최신도 0.15.0이었다 — [AMLB 부록](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)

### Inferences
- "예산별 포트폴리오 + 데이터 크기 기반 validation policy 선택 + 안전한 fallback"은 자체 시스템에 그대로 이식할 수 있는 단순하고 강력한 패턴이다.
- AMLB 기준 2023년 이후 auto-sklearn은 업데이트가 정체돼 있다. 설계 아이디어 참고용으로 보는 것이 맞다.

### Gaps
- auto-sklearn 2024–2026 유지보수·릴리스 현황: 확인 못함(0.15.0이 2024-04 기준 최신이라는 점만 확인).

## Q4. LightAutoML, H2O AutoML, 기타

### Takeaway
LightAutoML은 금융(Sber) 실무용으로 선형(L2)+LightGBM+CatBoost만 쓰고, expert rule 기반 기본값과 TPE(Optuna) 튜닝, 피처 선택, KFold OOF 기반 blending/stacking을 결합한다. H2O AutoML은 사전 정의한 config 포트폴리오와 random search, 두 종류의 Stacked Ensemble(전체 모델 / 알고리즘별 best)로 구성되며 추론 속도를 중시한다.

### Cited Findings
- LightAutoML 구성요소: Reader(원시 데이터와 task 타입을 받아 타입 추론과 CV fold 생성) → 여러 ML 파이프라인(전처리 단계에 최대 2번의 피처 선택 포함) → 같은 데이터에서 학습한 파이프라인들을 Blender로 (가중)평균하거나 다층 stacking — [LightAutoML](https://arxiv.org/abs/2109.01528) [older]
- TabularAutoML preset의 모델: L2 선형 모델, LightGBM, CatBoost. 모델 순서가 시간 관리에 중요하다(빠른 모델 먼저). 피처 선택 전략은 없음 / importance cut-off / 그 외. 기본 validation은 KFold CV이고, CV 루프에서 학습한 모델의 OOF 예측을 blending에 쓴다. GBM 튜닝은 expert rule 기본값과 Optuna TPE를 섞은 전략을 쓴다 — [LightAutoML](https://arxiv.org/abs/2109.01528)
- AMLB의 설명: LightAutoML은 빠른 추론과 해석 가능성을 지향하고, expert rule로 유망한 하이퍼파라미터와 검색 공간을 설계하며 TPE를 쓴다. AMLB 결과에서 AutoGluon(B)과 함께 **모든 설정에서 유의하게 더 좋은 순위**를 얻은 유이한 시스템이다 — [AMLB](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- H2O AutoML: 저자들이 만든 bespoke config 포트폴리오를 평가하고, H2O 지도학습 알고리즘 대부분에 early stopping을 건 random search를 한다. 알고리즘별 탐색 시간을 사전에 정해 XGBoost 같은 강한 알고리즘에 더 많은 시간을 준다. 실행 중 여러 시점에 "전체 모델 앙상블"과 "알고리즘별 best 모델 앙상블" 두 Stacked Ensemble을 학습한다. 전처리(결측 대체, 정규화, 인코딩)는 알고리즘별로 고정돼 있고 기본적으로 최적화하지 않는다. 추론 속도와 정확도의 균형을 노린다 — [AMLB](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- GAMA: 비동기 진화 알고리즘(NSGA-II, 성능과 파이프라인 길이 다목적)에 최종 Caruana 앙상블. TPOT: 유전 프로그래밍으로 임의 길이 파이프라인을 만들고, AMLB에서 거의 모든 설정 최하위였다 — [AMLB](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- TabRepo 4시간 정규화 오차: LightAutoML 0.466, H2O 0.526 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- AMLB 버전: LightAutoML 0.3.7.3(2023), H2O 3.40.0.4(2023), MLJAR 0.11.5 — [AMLB 부록](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)

### Inferences
- "GBDT 2종 + 선형 + 좋은 기본값 + OOF blending"만으로도 상위권(LightAutoML)이 가능하다. 최소 기능 버전(MVP) AutoML의 기준선으로 적합하다.
- 탐색 기법(BO, TPE, GP, random)보다 모델 다양성과 앙상블 구조가 성능 차이를 만든다는 증거가 반복된다(AMLB 저자들도 다른 시스템이 "search space에 의해 제한된다"고 추정).

### Gaps
- AutoKeras, MLJAR, TPOT2 등의 2024–2026 내부 구조: 이번 조사 범위에서 확인 못함.
- LightAutoML과 H2O의 2024년 이후 변경점: 확인 못함.

## Q5. Caruana greedy ensemble selection과 대안

### Takeaway
GES(greedy ensemble selection with replacement)는 검증 예측에 대해 모델을 하나씩 복원 추가해 가중치(선택 횟수 비율)를 얻는 방법이다. 희소 가중치를 내서 추론 비용이 작고, 구현이 단순하며, 과적합에 강하다. 그래서 auto-sklearn, AutoGluon, GAMA, Auto-PyTorch 등이 표준으로 쓴다. CMA-ES나 QO/QDO-ES 같은 대안은 검증 데이터에서는 더 좋지만 테스트로 일반화되는 이득은 제한적이다.

### Cited Findings
- GES는 매 iteration마다 검증 손실을 가장 줄이는 base model 하나를 (복원) 추가하는 결정적 탐색이다. 가중치는 희소해서 가중치 0인 모델을 제거하면 추론 시간과 앙상블 크기가 stacking 같은 비희소 방법보다 작다 — [Q(D)O-ES](https://arxiv.org/abs/2307.08364)
- AutoML 도입: auto-sklearn 1(2015)이 처음 썼고, 저자들은 GES가 stacking과 gradient-free 수치 최적화보다 낫다고 했다. 이후 대부분의 AutoML이 GES를 채택했다 — [Q(D)O-ES](https://arxiv.org/abs/2307.08364)
- TabRepo 시뮬레이션은 Caruana 40 step을 쓴다. 모든 모델 예측을 저장해 두므로 재학습 없이 앙상블 점수를 계산한다 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- QO-ES/QDO-ES(population 기반, QDO는 ensemble diversity를 behaviour space로 유지): AMLB 71개 분류 데이터셋에서 GES보다 순위가 자주 좋았지만 **유의성은 검증 데이터에서만** 나왔고 테스트로 일반화되지 않았다. diversity는 도움이 될 수 있으나 과적합 위험도 키운다 — [Purucker et al. 2023, Q(D)O-ES](https://arxiv.org/abs/2307.08364) [older]
- CMA-ES로 가중치를 직접 최적화하면 ROC AUC에서는 심하게 과적합해 GES에 지고(다중분류에서 유의), balanced accuracy에서는 GES보다 유의하게 낫다. GES에서 착안한 가중치 정규화(CMA-ES-ExplicitGES)를 넣으면 과적합을 막아 ROC AUC에서도 GES 이상이나 비슷한 수준이 되고 앙상블 크기도 작게 유지된다 — [Purucker & Beel, AutoML-Conf 2023](https://arxiv.org/abs/2307.00286); [PMLR](https://proceedings.mlr.press/v224/purucker23a.html) [older]
- TabArena: 앙상블 구성은 검증 데이터에 과적합하는 모델(ModernNCA, RealMLP)에 높은 가중치를 주는 경향이 있다. 그래서 리더보드 순위와 앙상블 가중치가 일치하지 않는다 — [TabArena](https://arxiv.org/html/2506.16791v4)
- 2025년 PSEO 논문은 base model 집계에도 과적합 위험이 있는데 기존 시스템에 효과적인 해법이 없다고 지적한다. 또 AutoGluon best_quality가 stacking을 2층으로 제한한다고 기술한다 — [PSEO arXiv 2508.05144](https://arxiv.org/pdf/2508.05144)

### Inferences
- GES가 표준으로 남은 이유는 (1) 희소성에 따른 추론 비용 통제, (2) 구현 단순성, (3) 정교한 대안이 검증 과적합으로 테스트 이득을 잃는 경향 때문이다. 자체 시스템은 GES를 기본으로 두고, metric이 thresholded(예: balanced accuracy)인 경우에만 정규화된 CMA-ES를 실험하는 순서가 합리적이다.
- 앙상블 가중치 학습용 OOF 예측은 반드시 CV 기반이어야 한다(아래 TabArena holdout 결과 참고).

### Gaps
- 2024–2026 새로운 post-hoc ensembling 방법(예: PSEO의 정량 결과)의 독립 재현 여부: 확인 못함.

## Q6. 벤치마크: AMLB, TabRepo, TabArena 결과와 함정

### Takeaway
AMLB(JMLR 2024)에서는 AutoGluon(best_quality)이 거의 모든 설정에서 최고 평균 순위였지만 2위와의 차이는 대개 유의하지 않았고, 추론 속도는 가장 느린 축이었다. TabRepo는 "포트폴리오 + Caruana 앙상블"만으로 stacking 없이 4시간 AutoGluon을 이겼다(정규화 오차 0.365 vs 0.389). TabArena(NeurIPS 2025 D&B)는 51개 정제 데이터셋, 내부 8-fold CV, 200개 random config + 앙상블로 평가했다. 튜닝만 하면 CatBoost가 1위지만 post-hoc 앙상블 후에는 TabM, LightGBM, RealMLP가 상위이고, 작은 데이터에서는 TabPFNv2가 큰 차이로 선두다. 전 모델 앙상블이 AutoGluon 1.3도 이겼다.

### Cited Findings
**AMLB (Gijsbers et al., JMLR 25(101), 2024)**
- 9개 프레임워크, 104개 task(분류 71, 회귀 33), 1시간과 4시간 예산. AWS m5.2xlarge(8 vCPU, 32GB, 100GB gp3) 사용. 프레임워크는 기본 설정에 'mode'(의도)만 지정했다 — [AMLB JMLR](https://www.jmlr.org/papers/v25/22-0493.html); [PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- 결과: AutoGluon(B)이 정확도 기준 거의 모든 설정에서 최고 순위, TPOT이 최하위. AutoGluon(B)은 대체로 2위와 유의차가 없지만 최하위권보다는 항상 유의하게 좋았다. 모든 설정에서 유의하게 더 좋은 순위를 받은 것은 AutoGluon(B)과 LightAutoML뿐이다. 나머지는 서로 순위가 비슷했다. tuned RF는 강한 baseline이다. 4시간 예산이 1시간보다 전반적으로 "slightly" 좋았다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- 통계: 결측은 constant predictor로 대체한 뒤 task별 순위를 평균하고, Friedman(p<0.05)과 Nemenyi 사후검정을 거친다. 성능은 RF(0)~최고(1)로 스케일링한다. Bradley-Terry tree로 데이터 크기, 차원, 클래스 불균형에 따라 순위가 달라지는 하위 집합을 찾았다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- 추론 시간: AutoGluon(B)의 높은 정확도는 다층 stacking+앙상블 때문에 "extremely slow inference"를 대가로 한다. H2O와 AutoGluon(HQIL)은 앙상블을 쓰면서도 빠르다. FLAML은 매우 빠르다. 프레임워크 간 추론 시간이 여러 자릿수 차이 나고, 모든 프레임워크가 Pareto 최적인 것은 아니다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- 실패 분석: 주 원인은 메모리와 시간이고, 근본적으로는 데이터셋 크기다. 불균형 데이터나 작은 데이터(yeast, wine-quality-white)에서 내부 validation split에 일부 클래스가 빠지는 실패가 있었다. 시간 초과는 예산을 1시간 넘게 초과할 때만 오류로 기록했고, 일부 프레임워크는 예산을 규칙적으로 넘기거나 훨씬 일찍 종료한다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- 방법론상 함정: (1) 실패를 무시하거나 같은 프레임워크의 다른 fold 성능으로 대체하면, 실패가 어려운 task에 몰리므로 성능이 과대평가된다. 그래서 constant predictor로 대체한다(강한 페널티). (2) label leakage와 near-duplicate 데이터셋은 제외한다. (3) 프레임워크마다 여러 설계 축이 다르므로 성능 차이를 특정 구성요소(예: 탐색 알고리즘)에 귀속시킬 수 없다. (4) 8 CPU는 오늘 기준 작은 하드웨어다. (5) 2021년 결과 일부를 재사용했다(별표 표시) — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)
- 사용 버전(2023 평가): AutoGluon 0.8.0, auto-sklearn 0.15.0, FLAML 1.2.4, GAMA 23.0.0, H2O 3.40.0.4, LightAutoML 0.3.7.3, MLJAR 0.11.5, NaiveAutoML 0.0.27, TPOT 0.12.0 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf)

**TabRepo (Salinas & Erickson, arXiv 2023, v3 2024-08)**
- 200개 분류/회귀 데이터셋, 10개 패밀리, 1,310 config. LightGBM, XGBoost, CatBoost, RF, ExtraTrees, MLP는 각각 default + random 200개, Linear와 KNN은 각각 51개, FT-Transformer와 TabPFN은 default 1개 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- Zeroshot 포트폴리오는 greedy로 만든다(기존 선택과 합쳤을 때 평균 오차가 가장 낮은 config 추가, Xu et al. 2010). 예산이 소진될 때까지 순서대로 학습하고, 지금까지 학습된 모델로 앙상블한다(anytime) — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- 4시간 정규화 오차(낮을수록 좋음): Portfolio+ensemble 0.365 < AutoGluon 0.389 < Portfolio 단일 best 0.434 < auto-sklearn2 0.455 < LightAutoML 0.466 < FLAML 0.513 < tuned+ensembled CatBoost 0.524 < H2O 0.526. 포트폴리오+앙상블은 stacking 없이 1h/4h/24h 모두에서 AutoML 시스템들을 이겼다. 다만 CD 다이어그램에서 AutoGluon과는 통계적으로 동률이다 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- 최고의 단일 패밀리(CatBoost)를 튜닝하고 앙상블해도 AutoML 시스템보다 나쁘다. 저자들은 여러 패밀리를 결합하지 못하기 때문이라고 본다 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)

**TabArena (Erickson, Purucker, Tschalzev, Holzmüller, Desai, Salinas, Hutter; NeurIPS 2025 D&B spotlight; v4 2025-11-03)**
- "living benchmark". 14개 벤치마크의 1,053개 데이터셋을 검토해 51개로 정제했다. 기준은 IID, 실제 예측 task, 비이미지 tabular, 과학적 사용 가능 라이선스, 문제적 leakage 없음, 학습 샘플 500~250,000 — [TabArena v4](https://arxiv.org/html/2506.16791v4)
- 모델 16개: RF, ExtraTrees, XGBoost, LightGBM, CatBoost, EBM, FastAI MLP, Torch MLP, RealMLP, TabM, ModernNCA, TabPFNv2, TabICL, TabDPT와 Linear, KNN baseline — [TabArena v4](https://arxiv.org/html/2506.16791v4)
- 프로토콜: 외부 평가는 3-fold CV를 2,500 샘플 미만이면 10회, 그 이상이면 3회 반복한다. 내부는 8-fold CV로 모델 선택과 앙상블을 한다. foundation model은 CV 앙상블 대신 train+val로 refit한다. 튜닝은 default + random 200 config, config당 1시간 제한이다. 보고 모드는 Default / Tuned / Tuned+Ensembled(Caruana식 가중 post-hoc) 세 가지 — [TabArena v4](https://arxiv.org/html/2506.16791v4)
- 지표: Elo(기본 RF = 1000, 400점 차 = 기대 승률 91%, 200회 bootstrap CI). 이진은 ROC AUC, 다중분류는 log-loss, 회귀는 RMSE. 보조 지표 Improvability = (err_i - best_err_i)/err_i × 100% — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- 하드웨어: CPU는 AWS M6i.2xlarge(8코어, 32GB), GPU는 L40S 48GB. 전체 실험 계산량은 병렬화 없이 15 wall-clock years — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- 결과: 기존 튜닝 체제에서는 CatBoost가 1위다. post-hoc 앙상블 후에는 신경망이 평균적으로 가장 강한 단일 모델이고, 상위 3개(TabM, LightGBM, RealMLP)는 앙상블 없이는 4위(CatBoost)보다 못하다. 즉 "peak performance는 post-hoc 앙상블 없이는 잘못 표현된다" — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- TabPFNv2 호환 33개 데이터셋(1만 샘플 이하, 500 피처 이하)에서는 TabPFNv2가 큰 차이로 1위이고, 튜닝+앙상블한 TabPFNv2가 AutoGluon 1.3(best_quality, 4h)도 이긴다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- TabArena 전체 모델로 시뮬레이션한 앙상블은 모든 단일 모델과 AutoGluon을 이긴다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- 효율: GBDT는 학습 비용 대비 여전히 강하다. RealMLP는 약 25개 이상의 config를 앙상블해야 GBDT를 추월한다. 튜닝+앙상블 TabM/RealMLP로 가면 추론 시간이 각각 약 15배, 100배 늘어난다. Pareto상 추론 효율이 좋은 것은 튜닝된 EBM과 CatBoost다 — [TabArena v4](https://arxiv.org/html/2506.16791v4)
- **Holdout 함정**: 모델 선택에 CV 대신 holdout을 쓰면 모든 모델이 크게 과소평가되고, 이미 앙상블을 내장한 모델이 유리해진다. 그래서 nested CV가 필요하다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- 상위 모델 간 pairwise 승률은 "rather moderate"해서 만능 해법은 없다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- 기존 벤치마크의 함정: 같은 이름의 데이터셋도 버전마다 전처리, 피처, 타깃이 달라 교차 비교가 무효가 될 수 있다. 원래 tabular가 아니거나 IID가 아닌 데이터, leak, 오래된 라이선스가 많다 — [TabArena v4](https://arxiv.org/html/2506.16791v4)
- 한계(자체 명시): 고정 200 config라 random search 분산이나 고급 HPO는 분석하지 못한다. config당 시간 제한 때문에 일부 경우 하드웨어에 의존한다. feature engineering이 없다. 모델 제공자가 벤치마크에 하이퍼파라미터를 과적합할 위험이 있다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791)
- AutoGluon 릴리스 노트의 TabArena 기반 주장: 1.4 extreme Elo +290(1.3 대비), 1.5 extreme은 1.4 extreme 대비 +60, 1.6 `noncommercial`이 TabArena 신규 SOTA — [whats_new](https://auto.gluon.ai/stable/whats_new/index.html) (자체 주장)

### Inferences
- 세 벤치마크 모두 "다패밀리 + 앙상블"이 단일 모델 튜닝을 이긴다는 같은 결론을 낸다. TabRepo 결과는 stacking 없이도 좋은 포트폴리오+GES만으로 AutoGluon과 동급이 가능함을 보여 주므로, 구현 우선순위를 정하는 데 근거가 된다.
- 평가 설계 함정 정리: (a) holdout 기반 선택은 편향된다 → 내부 CV, (b) 실패를 무시하면 과대평가된다 → baseline으로 대체, (c) 데이터셋 버전과 leakage 정제, (d) 시간 예산 준수 여부와 하드웨어 명시, (e) 순위·Elo·정규화 오차 등 집계 지표에 따라 결론이 달라질 수 있다 → 여러 지표를 병기, (f) 추론 시간을 함께 보고.

### Gaps
- TabArena **현재(2026-12) 라이브 리더보드의 정확한 Elo 수치와 순위**: tabarena.ai가 HF Gradio space로 리다이렉트되고 API 토큰이 필요해 확인 못함. 논문의 정확한 Elo 값도 그림(Figure 1/4)에만 있어 텍스트로 확인 못함.
- AMLB 2025 갱신 결과(AutoGluon 1.3 노트에서 언급)의 독립 출처: 확인 못함(AutoGluon 자체 주장만 있음).
- AMLB 웹사이트의 최신 결과 페이지: 이번에 조회하지 못함.

## Q7. 이 결과들이 함의하는 구체적 설계 교훈

### Takeaway
(1) 짧은 예산에서는 HPO보다 메타학습한 포트폴리오(zeroshot)를 순서대로 학습하는 편이 낫다. (2) 모델 선택과 앙상블은 k-fold OOF 위에서 해야 하고, 그 위에 GES를 올리는 것이 최소 핵심이다. (3) stacking은 추가 이득이 있지만 stacked overfitting 감지(DyStack 같은 장치)가 필요하다. (4) GBDT는 비용 대비 최강의 기본값이고, NN은 다수 config를 앙상블할 때 경쟁력이 생기며, 작은 데이터(약 1만 행 이하)에서는 tabular foundation model이 선두다. (5) 운영을 위해 refit_full이나 추론 제약을 설계 단계에서 포함한다.

### Cited Findings
- 포트폴리오 > 탐색: auto-sklearn 2.0 포트폴리오+SH가 1.0의 BO 기반 메타학습 warm start보다 상대오차를 65–78% 줄였다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074). TabRepo 포트폴리오+앙상블은 모든 AutoML 시스템을 이겼다(4h 0.365 vs AutoGluon 0.389) — [TabRepo v3](https://arxiv.org/html/2311.02971v3). AutoGluon 1.0 이후 기본값도 포트폴리오다 — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- 앙상블이 순위를 바꾼다: TabArena에서 post-hoc 앙상블 여부에 따라 1~4위가 뒤바뀐다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791). 단일 패밀리 튜닝+앙상블은 다패밀리 AutoML에 진다 — [TabRepo v3](https://arxiv.org/html/2311.02971v3)
- Stacking: AMLB 저자들은 다른 프레임워크가 시간이 늘어도 AutoGluon에 못 미치는 이유를 "stacking ensemble이 필요하다면 search space가 제한하기 때문"으로 추정한다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf). AutoGluon은 stacking 전 과적합 검출에 시간의 25%를 쓴다 — [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- Validation: CV > holdout(holdout은 과소평가하고 편향된다) — [TabArena PDF](https://arxiv.org/pdf/2506.16791). auto-sklearn 2.0은 데이터 크기에 따라 holdout/CV/SH를 자동 선택하고 범위 밖이면 가장 저렴한 정책으로 fallback한다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- 모델 패밀리: GBDT는 학습 비용 대비 강하고, RealMLP는 약 25개 이상 config를 앙상블해야 추월한다. 추론 비용은 TabM 약 15배, RealMLP 약 100배 — [TabArena v4](https://arxiv.org/html/2506.16791v4). foundation model(TabPFNv2)은 1만 행 이하에서 큰 차이로 선두다 — [TabArena PDF](https://arxiv.org/pdf/2506.16791). AutoGluon `extreme`은 1.4에서 30K 이하, 1.6에서 100K 행 이하에 FM을 적용한다 — [whats_new](https://auto.gluon.ai/stable/whats_new/index.html); [fit 문서](https://auto.gluon.ai/stable/api/autogluon.tabular.TabularPredictor.fit.html)
- 견고성: 실패는 대부분 메모리와 시간 때문이고 데이터 크기와 연관된다. 작은 데이터와 불균형 데이터에서 split에 클래스가 누락된다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf). auto-sklearn 2.0은 부분 학습 모델을 주기적으로 저장해 항상 예측을 보장한다 — [auto-sklearn 2.0](https://arxiv.org/abs/2007.04074)
- 비용 인지: FLAML의 ECI 기반 learner 스케줄링은 결과적으로 빠른 추론 모델을 만든다 — [AMLB PDF](https://www.jmlr.org/papers/volume25/22-0493/22-0493.pdf); [FLAML](https://arxiv.org/abs/1911.04706)
- 메타데이터 재사용: 모든 config의 OOF 예측을 저장하면 재학습 없이 포트폴리오와 앙상블을 오프라인 시뮬레이션할 수 있다(TabRepo, TabArena 아티팩트) — [TabRepo v3](https://arxiv.org/html/2311.02971v3); [TabArena v4](https://arxiv.org/html/2506.16791v4)

### Inferences
- 자체 AutoML 구축 우선순위 제안(근거 기반 추론):
  1. 견고한 전처리와 타입 추론, 그리고 실패해도 항상 무언가를 반환하는 fallback(constant → 선형 → 빠른 GBDT).
  2. 데이터 크기 기반 validation policy: 작으면 반복 k-fold, 크면 holdout. 클래스 누락을 막는 stratify를 포함한다.
  3. 공개 메타데이터(TabRepo/TabArena 아티팩트)로 오프라인 greedy 포트폴리오를 만들고 시간 예산 안에서 순서대로 학습.
  4. k-fold bagging OOF와 GES(원 정의대로 검증 최적 iteration 반환).
  5. (선택) 1층 stacking과 holdout 기반 stacked-overfitting 검출.
  6. (선택, GPU) 1만~10만 행 이하에서 TabPFN/TabICL 계열 추가. 라이선스 확인 필수.
  7. 배포용 refit_full과 추론 시간 제약.
- HPO(BO/TPE)는 포트폴리오가 소진된 뒤 남은 예산에서만 쓰는 2차 수단으로 두는 것이 현재 증거와 맞는다.

### Gaps
- "포트폴리오 vs BO" 비교의 예산별 crossover 지점(몇 시간 이상이면 BO가 따라잡는지)을 직접 측정한 2024–2026 연구: 확인 못함.
- Stacking 층수별 순이득을 정량화한 최신 독립 연구: 확인 못함.
- 대용량(100만 행 이상)과 고차원 데이터에서의 설계 교훈: TabArena가 25만 행 이하로 제한하므로 이번 출처로는 확인 못함.
