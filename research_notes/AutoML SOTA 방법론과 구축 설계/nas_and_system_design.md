# (A) NAS의 현재 위치 + (B) AutoML 시스템 소프트웨어 설계 패턴 (2024–2026 기준, 작성일 2026-12-22)

> 표기: [OLD]는 2023년 이전 자료. "확인 못함"은 이번 조사에서 원문을 열어 검증하지 못한 항목.
> 조사 범위: 웹 검색/페치 약 20회. 일부 공식 문서는 요약 페이지만 열람했기 때문에 세부 동작은 Gaps에 남겼다.

## A1. 고전 NAS 기법(one-shot/DARTS, zero-cost proxy, predictor, HW-aware, 벤치마크)의 현 상태

### Takeaway
2023년 대규모 서베이(White et al., "Insights from 1000 Papers")가 사실상의 정리본이다. weight-sharing은 rank disorder와 DARTS의 skip-connection 편향 문제가 남아 있고, zero-cost proxy는 #params/FLOPs 같은 단순 기준선과 크게 다르지 않으며, random/local search는 여전히 필수 비교 기준이다. 2024–2026년에 이 고전 계열을 다시 정리한 대형 서베이는 찾지 못했다.

### Cited Findings
- [OLD] White, Safari, Sukthanker, Ru, Elsken, Zela, Dey, Hutter, "Neural Architecture Search: Insights from 1000 Papers" (arXiv 2023-01). 분류축은 search space / search algorithm / speedup technique이고, 2020년 이후 NAS 논문이 1000편을 넘었다 — [arXiv 2301.08727](https://arxiv.org/abs/2301.08727)
- One-shot은 "supernet 순위 ≈ 단독 학습 순위"라는 가정에 기대는데, 이 가정이 깨지는 현상을 "rank disorder"라 부른다. 가정의 성립 여부는 "search space design, the techniques used to train the one-shot model, and the dataset"에 달려 있다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- DARTS 계열 문제: skip connection 선호, "often converges to sharp local minima"(그래서 Robust-DARTS, Smooth-DARTS가 나옴), gradient 근사가 "not guaranteed to converge", supernet 메모리가 후보 연산 수에 비례 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- Zero-cost proxy는 보통 5초 미만에 끝나지만 "simple baselines such as 'number of parameters' and 'FLOPs' are surprisingly competitive with all leading techniques"이고, 큰 search space에서는 "may be unreliable". 저자들은 이를 "weak learners"로 보고 BO나 one-shot에 섞어 쓰라고 권한다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- Performance predictor의 세 갈래: learning-curve extrapolation, zero-cost proxy, low-fidelity(부분 데이터/작은 데이터셋). 이를 쓰는 multi-fidelity 알고리즘으로 SH, Hyperband, BOHB, DEHB, ASHA를 든다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- Random search는 잘 다듬어진 search space에서 "performs surprisingly well"이며 "highly recommended as a baseline". Local search는 작은 공간과 큰 공간 모두에서 강한 기준선이다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- 재현성: "It is nearly impossible to reproduce NAS methods without the full code." 학습 파이프라인, search space, 하이퍼파라미터, seed를 공개하고, NAS 하이퍼파라미터는 한 데이터셋에서 정한 뒤 고정하며, 다회 실행과 시간 대비 성능 곡선을 보고하라고 권한다. Lindauer & Hutter(2020) 체크리스트 사용도 권장 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- 벤치마크: NAS-Bench-101은 "the first tabular NAS benchmark"(423,624개 아키텍처, CIFAR-10, seed 3개). NAS-Bench-201은 6,466개(CIFAR-10/100, ImageNet-16-120). Surr-NAS-Bench-DARTS(옛 이름 NAS-Bench-301)는 6만 개 DARTS 아키텍처로 만든 첫 surrogate 벤치마크. HW-NAS-Bench-201은 6개 디바이스의 하드웨어 비용을 담고 있다. 저자들은 "over-reliance on a few benchmarks can lead to the field over-fitting"이라고 경고한다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- Hardware-aware NAS는 constrained 또는 multi-objective 문제로 다룬다. HW 비용은 연산별 비용의 합이나 surrogate로 추정한다. 서베이 본문에서 Once-for-All은 인용과 그림 캡션에만 등장한다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- 서베이가 제시한 미래 과제: one-shot 방법 간 "large-scale, fair comparison"이 부족하다는 점, zero-cost proxy가 "when and why" 작동하는지, 계층적 search space, NAS+HPO를 합친 전체 파이프라인 자동화 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- Transformer NAS는 주로 evolutionary 또는 one-shot 방식을 쓰며, 합의된 "best" search space는 없다. 사례로 Primer(decoder-only, evolution으로 squared ReLU와 depthwise conv 발견), BERT 압축용 supernet, AutoFormer(ViT)를 든다 — [White et al. HTML](https://arxiv.org/html/2301.08727v2)
- 2024 SLM 서베이: 초기 NAS는 비전과 BERT 중심이었고, 1B 이상 LLM에서는 탐색 비용이 너무 크다. MobileLLM이 좁은 범위의 targeted search 사례로 언급된다 — [arXiv 2410.20011](https://arxiv.org/pdf/2410.20011) (검색 스니펫 기준)

### Inferences
- "abandoned"라고 단정할 근거는 찾지 못했다. 다만 DARTS류 순수 weight-sharing은 신뢰성 문제 때문에 이제 단독 해법이 아니라 predictor·proxy와 섞어 쓰는 "weak signal"로 밀려난 것으로 보인다.
- 직접 NAS를 구현한다면 random search와 local search 기준선부터 두어야 한다. 이게 서베이의 가장 실용적인 교훈이다.

### Gaps
- Once-for-All 원 논문(Cai et al., 2020)과 HW-NAS-Bench 원문은 열람하지 못했다. 위 내용은 서베이에 나온 언급만 옮긴 것이다(확인 못함).
- 2024–2026년에 고전 NAS(DARTS/proxy/predictor)를 종합한 신규 서베이는 검색으로 찾지 못했다.
- Li & Talwalkar 2019 "Random Search and Reproducibility for NAS" 원문은 열람하지 못했다(확인 못함).

## A2. 2024–2026 NAS: LLM 압축 탐색, LLM-guided 탐색, 표형(tabular) NAS — 표형 AutoML에 NAS를 넣을 가치가 있나

### Takeaway
파운데이션 모델 시대의 NAS는 "처음부터 아키텍처를 찾는" 일에서 "큰 부모 모델을 pruning·distillation으로 줄이면서 서브구조를 고르는" 일로 무게가 옮겨갔다(NVIDIA Minitron, Puzzle). 여기에 LLM을 변이 연산자로 쓰는 evolutionary search(AlphaEvolve, LLM-NAS 등)가 새 흐름으로 붙었다. 표형 쪽에서는 NAS 연구가 이어지고는 있지만, 대표 프레임워크 AutoGluon은 NAS 대신 앙상블/스태킹, 그리고 2025년부터는 tabular foundation model(TabPFN류) 포트폴리오에 투자하고 있다.

### Cited Findings
- **Minitron** (NVIDIA, NeurIPS 2024): neuron, head, embedding channel, depth 축으로 structured pruning한 뒤 KD로 재학습한다. Nemotron-4 15B에서 파생 모델을 만들 때 처음부터 학습하는 것보다 "up to 40× fewer training tokens"가 든다. width pruning은 재학습 후에야 depth pruning보다 낫다 — [arXiv 2407.14679](https://arxiv.org/html/2407.14679v2), [NeurIPS 2024 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/4822991365c962105b1b95b1107d30e5-Paper-Conference.pdf)
- **Minitron in practice** (2024-08): Llama 3.1 8B와 Mistral NeMo 12B에 적용했다. 원 논문의 NAS 단계는 생략하고 원 논문에서 얻은 아키텍처 교훈을 그대로 썼다. 4B width-pruned 모델이 정확도에서 앞서고, 추론 속도는 depth 2.7×, width 1.8×(대비 Llama 3.1 8B) — [arXiv 2408.11796](https://arxiv.org/pdf/2408.11796v3), [NVIDIA blog](https://developer.nvidia.com/blog/how-to-prune-and-distill-llama-3-1-8b-to-an-nvidia-llama-3-1-minitron-4b-model)
- **Puzzle** (NVIDIA, 2024-11, v5 2025-06): LLM용 "decomposed NAS". (1) 층마다 블록 변형을 blockwise local distillation으로 병렬 학습하고, (2) MIP로 하드웨어 제약 아래 가장 정확한 조합을 고르고, (3) global KD로 마무리한다. Llama-3.1-Nemotron-51B(70B에서 파생)는 H100 한 장에 들어가며, 정확도 98.4%를 유지하면서 throughput 2.17×를 냈다. 학습 토큰은 45B였다. v5에서 Llama-3.3-Nemotron-49B가 추가됐다 — [arXiv 2411.19146](https://arxiv.org/html/2411.19146v5)
- **AlphaEvolve** (DeepMind, 2025-05): 문제 명세, evaluator, seed 프로그램을 받아 Gemini Flash(폭)와 Pro(깊이)가 코드를 변이하고, 프로그램 DB가 evolutionary 선택을 맡는다. Gemini 커널을 23% 빠르게 해 학습 시간을 약 1% 줄였다. 2026-07 Google Cloud GA — [arXiv 2506.13131](https://arxiv.org/abs/2506.13131), [DeepMind blog](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [Google Cloud blog](https://cloud.google.com/blog/products/ai-machine-learning/alphaevolve-on-google-cloud). 이 자료는 "아키텍처 탐색"이라기보다 일반 알고리즘/코드 탐색이다.
- **LLM-NAS** (2025-10): hardware-aware NAS에서 LLM을 evolutionary operator로 쓰고, 탐색 비용이 days가 아니라 minutes라고 보고한다. 동시에 LLM이 좁은 공간만 반복 제안하는 "exploration bias"도 관찰했다 — [arXiv 2510.01472](https://arxiv.org/html/2510.01472v4) (검색 스니펫 기준)
- **SEKI** (2025-02): LLM이 현재 아키텍처와 성능을 분석해 개선안을 내는 self-evolution 방식 NAS — [arXiv 2502.20422](https://arxiv.org/html/2502.20422v1) (스니펫 기준)
- **RevoNAD** (2025-12): reflective evolutionary exploration과 Pareto-guided selection(정확도/효율/지연/다양성) — [arXiv 2512.05403](https://arxiv.org/abs/2512.05403v1) (스니펫 기준)
- 2026 후속: "LLM as a Tool, Not an Agent"(tree transformation + Bayesian planning) — [arXiv 2604.16555](https://arxiv.org/pdf/2604.16555), feedback-memory 방식 — [arXiv 2603.12091](https://arxiv.org/html/2603.12091v1) (스니펫 기준)
- **표형 NAS**: [OLD] TabNAS(Google, NeurIPS 2022)는 rejection sampling으로 자원 제약을 처리하는 RL 기반 NAS다 — [arXiv 2204.07615](https://arxiv.org/pdf/2204.07615). ATLAS(2024-03)는 anytime 표형 NAS로 탐색 시간이 최대 82.75× 줄었다고 보고한다 — [arXiv 2403.10318](https://arxiv.org/abs/2403.10318). pTNAS(ICML 2026, PMLR v306) — [PMLR](https://proceedings.mlr.press/v306/xing26a.html)
- [OLD] AutoGluon-Tabular 논문(2020-03)은 multi-layer stacking으로 "ensembling multiple models and stacking them in multiple layers"를 내세우며, 모델/HPO 선택 중심의 기존 AutoML과 대비시킨다 — [arXiv 2003.06505](https://arxiv.org/abs/2003.06505)
- AutoGluon 1.4(2025 중반): RealMLP, TabM, TabPFNv2, TabICL, Mitra가 추가됐고, meta-learned TabArena 포트폴리오를 쓰는 `extreme` 프리셋이 나왔다(≤30k 샘플, GPU 권장). 1.5: RealTabPFN-2/2.5, TabDPT 등. 1.6: TabPFN-3, TabICLv2 등 — [AutoGluon What's New](https://auto.gluon.ai/stable/whats_new/index.html)

### Inferences
- 표형 AutoML에 NAS를 1차 기능으로 넣을 근거는 약하다. 대표 시스템 AutoGluon의 방향은 "MLP 아키텍처 탐색"이 아니다. 잘 튜닝된 고정 아키텍처(RealMLP, TabM)와 사전학습 모델(TabPFN/TabICL)을 포트폴리오에 넣고 앙상블한다. 그래서 MLP는 작은 HPO 공간(층 수/폭/dropout)으로 다루고, NAS는 선택적 플러그인 정도로 두는 쪽이 비용 대비 합리적이다. 이것은 추론이고 직접 비교한 벤치마크는 찾지 못했다.
- LLM 시대 NAS의 실용 형태는 "부모 모델 → 압축 → 제약 최적화(MIP)"다. 표형 AutoML에 굳이 적용한다면 큰 앙상블을 작은 모델로 distill하는 refit/distill 단계가 이에 가깝다.

### Gaps
- EvoPrompting(Chen et al., 2023), LLMatic(Nasir et al., 2023) 원문은 이번에 열람하지 못했다(확인 못함).
- 표형 NAS(TabNAS/ATLAS)를 GBDT나 AutoGluon 앙상블과 같은 조건에서 비교한 결과는 찾지 못했다.
- AutoGluon이 NAS를 공식적으로 "제외했다"고 밝힌 문서는 찾지 못했다. 2020 논문 스니펫에는 NAS가 범위 밖이라고 언급돼 있다고 하지만, 원문 문장은 직접 확인하지 못했다.

## B1. 실제 AutoML 프레임워크의 모듈 분해 (AutoGluon, FLAML, auto-sklearn/SMAC, Optuna, Ray Tune)

### Takeaway
공통 골격은 (1) 사용자 진입점(Predictor/AutoML/Study/Tuner), (2) 오케스트레이터(Learner→Trainer, SMBO, Tuner), (3) 모델 추상 인터페이스(AbstractModel, Estimator)와 레지스트리, (4) 탐색기(Sampler/Searcher), (5) 스케줄러/pruner, (6) 실행기(runner, Dask, Ray), (7) 결과 저장소(runhistory, storage, ResultGrid)다. 탐색기와 스케줄러를 분리하는 것은 Optuna와 Ray Tune이 명시적으로 따르는 패턴이다.

### Cited Findings
**AutoGluon**
- `tabular/src/autogluon/tabular/` 아래에 `configs/ experimental/ learner/ models/ predictor/ registry/ testing/ trainer/ tuning/`이 있다 — [GitHub tree](https://github.com/autogluon/autogluon/tree/master/tabular/src/autogluon/tabular)
- `AbstractModel` (core/models/abstract/abstract_model.py): `fit()`은 템플릿 메서드이고 docstring이 "_fit을 오버라이드하라"고 한다. 그 밖에 `validate_fit_args`, `preprocess`, `get_minimum_resources`(기본 `{"num_cpus": 1}`), `estimate_memory_usage`, `_get_default_searchspace`, `_get_default_auxiliary_params`, `_post_fit`(predict_1_time 측정), `_check_features_not_mutated`가 있다 — [abstract_model.py](https://raw.githubusercontent.com/autogluon/autogluon/master/core/src/autogluon/core/models/abstract/abstract_model.py)
- 시간 처리: `_preprocess_fit_args`가 `time_limit`에 `max_time_limit_ratio`를 곱하고 `max_time_limit`/`min_time_limit`로 자른다. 전처리 시간을 빼고 남은 시간이 0 이하이면 `TimeLimitExceeded`를 던진다. 메모리 처리: `_validate_fit_memory_usage`, `_validate_fit_gpu_memory_usage`가 있고, bagging에서는 `approx_mem_size_req`로 fold별 추정을 건너뛸 수 있다. `NotEnoughMemoryError`, `NotEnoughCudaMemoryError`를 import한다 — [abstract_model.py](https://raw.githubusercontent.com/autogluon/autogluon/master/core/src/autogluon/core/models/abstract/abstract_model.py)
- 커스텀 모델은 `_fit`과 `_preprocess`가 필수다. 기본값은 `_set_default_params`로 정하고 사용자 값이 키 단위로 덮어쓴다. 모델 클래스를 `hyperparameters` dict의 키로 넘겨 등록하고, `BaggedEnsembleModel(CustomModel())`로 bagging한다. 탐색 공간은 `space.Int/Real/Categorical`로 정의한다. 노트북에 정의한 클래스는 병렬 fold에서 pickle 문제가 생길 수 있다 — [AutoGluon custom model tutorial](https://auto.gluon.ai/stable/tutorials/tabular/advanced/tabular-custom-model.html)
- 1.5–1.6: 메모리 추정 신뢰성 개선, GPU-aware 병렬 bagging 예산, per-fold random seed, `validation_structure`(group/temporal 유지), 모델별 feature generator 선언(`ag.model_specific_feature_generator_kwargs`). 모델 파라미터는 생성 후 immutable이 됐다(1.7에서 예외 발생). 1.4 이전에 저장한 모델은 로드할 수 없다 — [AutoGluon What's New](https://auto.gluon.ai/stable/whats_new/index.html)

**FLAML**
- 진입점은 `AutoML.fit(time_budget, max_iter, estimator_list, metric, eval_method, split_type, retrain_full, n_jobs, n_concurrent_trials, use_spark, ensemble, starting_points, ...)`. 커스텀 estimator는 `SKLearnEstimator`를 상속하고 `search_space` classmethod(각 항목은 `domain`, `init_value`, `low_cost_init_value`)를 정의한 뒤 `automl.add_learner(name, cls)`로 등록한다. HPO 알고리즘은 CFO와 BlendSearch(Ray 병렬용). 제약은 `train_time_limit`, `pred_time_limit`, `metric_constraints`로 건다 — [FLAML Task-Oriented AutoML](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML)

**SMAC3 / auto-sklearn**
- SMAC3 모듈 구성: Facades(AlgorithmConfiguration, Blackbox, Hyperband, HyperparameterOptimization, MultiFidelity, Random), Runner(target function, script, Dask), Intensifier(standard, SH, Hyperband), Initial design(default, factorial, LHS, random, Sobol), Acquisition function과 maximizer, Runhistory(encoder 포함), Models(GP, RF, multi-objective), ask-and-tell. RF는 C++로 구현돼 있다 — [SMAC3 docs](https://automl.github.io/SMAC3/main/)
- auto-sklearn: 병렬화는 `n_jobs`로 Dask.distributed를 쓰며 worker끼리 파일시스템을 공유해야 한다. 파이프라인당 스레드 1개(threadpoolctl). 앙상블은 Caruana ensemble selection이고 `ensemble_size`, `ensemble_nbest`, `max_models_on_disc`로 제어한다. 기본값에서 앙상블 구축은 새 설정 평가와 "interleaved"된다. `include`/`exclude`로 공간을 제한하고, 권장 메모리 한도는 3–6GB — [auto-sklearn manual](https://automl.github.io/auto-sklearn/master/manual.html)
- [OLD] Auto-sklearn 2.0(JMLR 2022): meta-feature가 필요 없는 포트폴리오 meta-learning과 bandit 기반 예산 배분(PoSH). 10분 실행이 1.0의 1시간 실행보다 낫다 — [arXiv 2007.04074](https://arxiv.org/abs/2007.04074)

**Optuna**
- Study/Trial 구조이고, objective 안에서 `trial.suggest_*`를 호출하는 define-by-run 방식이다 — [Optuna tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/001_first.html)
- Sampler 목록: AutoSampler(OptunaHub), Random, TPE, GP, CmaEs, NSGAII/III, QMC, BruteForce, Grid, PartialFixed. conditional space를 제대로 지원하는 것은 Auto, Random, TPE(`group` 옵션), BruteForce다. 분산 실행에는 TPE `constant_liar`를 권한다. `n_jobs!=1`이면 재현이 어렵다. 권장 trial 수는 TPE 100–1000, GP 약 500 이하 — [Optuna samplers](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html)

**Ray Tune**
- Trainable(function API 권장, `tune.report`), search space(`tune.uniform/choice/sample_from/grid_search`), Search Algorithm(HyperOpt, Optuna, BOHB 등 연동, `ConcurrencyLimiter`, 다중 seed용 `Repeater`), Scheduler(FIFO 기본, ASHA 권장, HyperBand, PBT, PB2, `ResourceChangingScheduler`). 이렇게 탐색기와 스케줄러가 분리돼 있다. `Tuner`, `TuneConfig`, `RunConfig`, `ResultGrid`가 있고, Hyperband/BOHB/PBT는 checkpointing이 필요하다 — [Ray Tune key concepts](https://docs.ray.io/en/latest/tune/key-concepts.html)

### Inferences
- 자체 설계 시 참고할 레이아웃(추론): `api/`(Predictor) → `learner/`(라벨·피처 전처리, 문제 유형 추론) → `trainer/`(모델 스케줄, 시간 배분, 스태킹/앙상블) → `models/`(AbstractModel + 구현체) + `registry/`(이름→클래스) → `search/`(space 정의, sampler) + `scheduler/`(조기중단) → `runner/`(로컬/프로세스/Ray) → `storage/`(trial 기록, 모델 아티팩트).
- AbstractModel은 템플릿 메서드 패턴(공개 `fit`이 시간/메모리 검사를 하고 `_fit`이 실제 학습)으로 두는 게 좋다. 그래야 예산 관리가 모든 모델에 빠짐없이 적용된다.

### Gaps
- AutoGluon `AbstractTrainer`, `AbstractLearner`의 내부 메서드는 이번에 열람하지 못했다(확인 못함).
- auto-sklearn ensemble builder가 "별도 프로세스"로 돈다는 점은 문서에서 확인하지 못했다. 문서에는 "interleaved"라고만 나와 있다.
- SMAC3의 walltime/memory 제한(pynisher) 세부, Optuna storage(RDB/JournalStorage), Ray Tune FailureConfig는 열람한 페이지에 없었다.
- ConfigSpace와 hyperopt의 conditional space 문법 원문은 열람하지 못했다(확인 못함).

## B2. 검증 설계, 예산·병렬·재현성, 프로덕션(refit/distill/latency)

### Takeaway
열람한 문서에서 확인되는 검증 옵션은 holdout/CV(FLAML, auto-sklearn), bagging 래퍼(AutoGluon), group/time split(FLAML `split_type`, AutoGluon 1.6 `validation_structure`)이다. 프로덕션 쪽에서는 FLAML의 `retrain_full`과 `pred_time_limit`, AutoGluon의 predict_1_time 측정과 `distill()`이 근거가 된다. OOF 기반 스태킹의 세부 구현은 원문으로 확인하지 못했다.

### Cited Findings
- FLAML: `eval_method="holdout"`(`split_ratio` 기본 0.1) 또는 `"cv"`(`n_splits` 기본 5). `split_type` 기본값은 분류 stratified, 회귀 uniform, 예측 time, 랭킹 group이며 커스텀 KFold도 받는다. `retrain_full`은 True/False/"budget"이다 — [FLAML docs](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML)
- FLAML 모델 수준 제약 `train_time_limit`, `pred_time_limit`. warm start는 `starting_points` — [FLAML docs](https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML)
- AutoGluon 1.6 `validation_structure`는 그룹/시계열 데이터가 검증 분할에서 깨지지 않게 한다. 1.5에는 per-fold random seed와 validation 기법 선택 로직 리팩터가 들어갔다 — [AutoGluon What's New](https://auto.gluon.ai/stable/whats_new/index.html)
- AutoGluon `_post_fit`은 `predict_1_time`(단건 추론 시간)을 기록한다. 이 값은 지연 기반 모델 선택에 쓸 수 있다 — [abstract_model.py](https://raw.githubusercontent.com/autogluon/autogluon/master/core/src/autogluon/core/models/abstract/abstract_model.py)
- AutoGluon 1.6 노트에는 `distill()` 로깅 수정만 언급돼 있다. 버전 간 모델 호환이 깨지므로(1.4 이전 로드 불가) 업그레이드할 때 재학습이 필요하다 — [AutoGluon What's New](https://auto.gluon.ai/stable/whats_new/index.html)
- 재현성: Optuna는 병렬(`n_jobs!=1`)에서 재현이 어렵다 — [Optuna samplers](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html). NAS 측 권고는 seed와 전체 코드 공개 — [White et al.](https://arxiv.org/html/2301.08727v2)
- 병렬과 자원: auto-sklearn은 Dask에서 파이프라인당 1스레드로 고정하고 BLAS 스레드 환경변수를 1로 둔다 — [auto-sklearn manual](https://automl.github.io/auto-sklearn/master/manual.html). Ray Tune은 trial별 자원과 `ConcurrencyLimiter`를 쓴다 — [Ray Tune](https://docs.ray.io/en/latest/tune/key-concepts.html)
- 저장 공간: auto-sklearn `max_models_on_disc`로 디스크에 남기는 모델 수를 제한한다 — [auto-sklearn manual](https://automl.github.io/auto-sklearn/master/manual.html)

### Inferences
- 스태킹을 하려면 k-fold bagging으로 모든 학습 행의 OOF 예측을 만들고, 그 OOF를 다음 층 입력과 Caruana ensemble selection의 학습 데이터로 써야 누수가 없다. 일반적으로 알려진 설계지만 이번에 원문으로 확인하지는 못했다.
- 전처리(타깃 인코딩 등)는 반드시 fold 안에서 fit해야 한다. AutoGluon이 `_preprocess`를 모델 내부, 즉 fold 안에 두는 구조가 이를 자연스럽게 보장한다(추론).
- 시계열은 time split, 그룹 데이터는 group split을 기본값으로 두는 FLAML 방식이 단순하고 안전하다.

### Gaps
- AutoGluon의 repeated bagging(`num_bag_sets`), `refit_full`, stack level 간 OOF 전달 코드는 열람하지 못했다(확인 못함).
- ONNX 등 모델 export, 실험 추적(MLflow 연동) 관련 1차 자료는 이번 조사에서 확보하지 못했다.
- fault tolerance(Ray Tune restore/FailureConfig, Optuna RDB 재개)의 원문 확인은 못 했다.
