# HPO 및 알고리즘 선택(CASH) SOTA 방법론 — AutoML 구축 관점 (기준일 2026-12-22)

> 표기 규칙: [2024+] = 2024–2026 자료, [기초] = 2023 이전 기초 문헌. "(본 세션 미검증)" = 저자가 아는 표준 arXiv ID로 링크했으나 이번 조사에서 페이지를 직접 열어 확인하지 못한 항목. 수치는 원문/검색 결과에 나온 것만 적었다.

## 1. Bayesian optimization 변형: GP(BoTorch/Ax, qEI/qNEI, SAASBO, TuRBO), RF 기반 SMAC3, TPE — 언제 무엇을 쓰나

### Takeaway
연속형·저~중차원·고비용 평가에서는 GP-BO(특히 LogEI 계열 획득함수 + 차원 스케일된 lengthscale prior)가 표본 효율 최상위이고, 범주형/조건부 공간·저비용 대량 trial·병렬에서는 TPE 또는 RF-SMAC가 실무 기본값이다. 2024년 이후 "고차원에서는 특수 HDBO(SAASBO/TuRBO)가 필요하다"는 통념이 Hvarfner et al.(ICML 2024)로 상당 부분 약화됐다.

### Cited Findings
- [2024+] Hvarfner, Hellsten, Nardi (ICML 2024, PMLR 235:20793-20817): 고차원에서 vanilla BO가 실패하는 원인은 목적함수 복잡도 가정이며, GP lengthscale prior를 차원에 따라 스케일링하는 단순한 수정만으로 vanilla BO가 SOTA HDBO 방법들을 다양한 실제 과제에서 "substantially outperforming", 수천 차원까지 동작한다고 보고 — [arXiv 2402.02229](https://arxiv.org/abs/2402.02229v4), [PMLR](https://proceedings.mlr.press/v235/hvarfner24a.html)
- [기초/2023] LogEI (Ament et al., Meta, NeurIPS 2023): EI는 개선 확률이 낮은 영역에서 double precision으로 정확히 0이 되어 최적화가 어렵고, 이 문제는 관측 수·차원·제약 수가 늘수록 심해짐. LogEI는 EI와 같은(또는 근사적으로 같은) 최적점을 가지면서 수치적으로 최적화가 쉬움. qEI, qNEI(→qLogNEI), 제약 EI, EHVI/qEHVI로 확장되며 모두 BoTorch에 구현 — [arXiv 2310.20708](https://arxiv.org/html/2310.20708v3), [BoTorch logei 소스](https://pytorch.org/botorch/api/_modules/botorch/acquisition/logei.html)
- BoTorch qLogNEI는 MC 기반 batch Log Noisy EI: log(qNEI(X)) = log E(max(max Y − max Y_baseline, 0)) — [BoTorch docs](https://pytorch.org/botorch/api/_modules/botorch/acquisition/logei.html)
- [기초] SAASBO (Eriksson & Jankowiak, UAI 2021): sparse axis-aligned subspace prior(half-Cauchy 계열 shrinkage prior)로 소수 차원만 중요하다고 가정, HMC/NUTS로 추론 — [arXiv 2103.00349](https://arxiv.org/abs/2103.00349) (본 세션 미검증)
- [기초] TuRBO (Eriksson et al., NeurIPS 2019): 여러 local trust region 내 GP + Thompson sampling, 대규모 평가 예산 고차원 문제 대상 — [arXiv 1910.01739](https://arxiv.org/abs/1910.01739) (본 세션 미검증)
- [기초] HEBO: 비선형 입력/출력 warping, exact marginal log-likelihood 최적화, 다목적 획득함수 앙상블(진화적 최적화). NeurIPS 2020 Black-Box Optimisation Challenge 1위. JAIR 2021 버전은 108개 ML HPO 과제에서 기존 블랙박스 최적화기를 유의하게 능가한다고 보고 — [arXiv 2012.03826](https://arxiv.org/abs/2012.03826), [PyPI HEBO](https://pypi.org/project/HEBO/0.3.2)
- [2024+] TPE 해설 논문(Watanabe, arXiv 2304.11127, 최신 개정 2025-09): TPE의 각 control parameter(γ 분위수, bandwidth, prior weight 등) 역할 설명 + ablation, ablation에서 도출한 권장 설정이 TPE 성능을 개선함을 보임 — [arXiv 2304.11127](https://arxiv.org/html/2304.11127v4)
- 위 논문의 multivariate kernel vs univariate kernel 비교(“multivariate가 특히 저차원·충분한 평가 수에서 유의하게 우세”)는 2차 요약(alphaXiv)에서만 확인, 원문 대조 못함 — [alphaXiv overview](https://alphaxiv.org/overview/2304.11127v4)
- [2024+] Optuna 5.0: 단일목적 기본값이 multivariate TPE + constant_liar(병렬용) 로 변경, 다목적 기본값도 NSGAIISampler → TPESampler. 단, 이 요약의 일부는 3rd-party 블로그 출처, constant_liar 기본화(#6738)·다목적 기본 TPE(#6766)는 release notes 항목 — [newreleases.io Optuna 5.0.0](https://newreleases.io/project/pypi/optuna/release/5.0.0), [aicybr 블로그(2차)](https://aicybr.com/blog/optuna-5-rustuna-0-1-release-guide)
- Optuna TPESampler는 v4.0에서 크게 빨라졌고, NSGAIISampler가 지원하지 않는 dynamic search space, categorical distance 처리를 지원 — [Optuna samplers 문서](https://optuna.readthedocs.io/en/latest/reference/samplers/index.html)
- [기초] SMAC3: RF surrogate(범주형/조건부에 강함) 기반, HPO/multi-fidelity/알고리즘 구성(AC) facade 제공 — [arXiv 2109.09831 (JMLR 2022)](https://arxiv.org/abs/2109.09831) (본 세션 미검증; 공식 docs 페이지 fetch는 404)

### Inferences
- 선택 가이드(추론): (a) 연속형 ≤ 수십 차원, trial 수 수백 이하, 평가 고비용 → GP-BO (BoTorch qLogNEI / Optuna GPSampler / HEBO). (b) 범주형·조건부 다수, trial 수천, 저비용 → TPE(multivariate, group) 또는 SMAC3 RF. (c) 고차원 연속 → 우선 Hvarfner식 vanilla GP 시도, 소수 유효 차원 가정이 강하면 SAASBO, 평가 예산이 수천 이상이면 TuRBO.
- Optuna 5.0이 기본값을 multivariate TPE로 바꾼 것은 "범용 AutoML 기본 sampler로는 GP보다 TPE"라는 실무적 판단으로 해석 가능.

### Gaps
- SAASBO/TuRBO를 2024+ 벤치마크에서 Hvarfner 방법과 직접 비교한 독립 재현 결과는 이번 조사에서 확인 못함.
- SMAC3 facade별 surrogate/intensifier 세부는 docs 페이지 404로 확인 못함.

## 2. Multi-fidelity: SH, Hyperband, ASHA, BOHB, DEHB, DyHPO, PriorBand, ifBO/FT-PFN, LC-PFN — 무엇이 이기나

### Takeaway
"단일 승자"는 없다. 각 방법이 자기 논문 벤치마크에서 SOTA를 주장하지만 DEHB·DyHPO·PriorBand·ifBO를 한 벤치마크에서 공정 비교한 독립 연구는 찾지 못했다. 일관된 사실은 (1) 소예산에서 multi-fidelity 이득이 크고 대예산에서는 줄어든다(HPOBench), (2) 2024년 흐름은 freeze-thaw + PFN 기반 in-context 학습곡선 외삽(ifBO)이 DL HPO 벤치마크에서 최신 SOTA를 주장한다는 것.

### Cited Findings
- [기초] HPOBench: multi-fidelity 최적화기는 소예산 구간에서 큰 speedup, 대예산에서는 multi-fidelity의 유용성이 감소 — [arXiv 2109.06716](https://arxiv.org/pdf/2109.06716)
- [기초] Hyperband = Successive Halving을 여러 bracket(공격성 수준)으로 반복하여 최소 fidelity 선택 문제를 헤지 — [arXiv 1603.06560](https://arxiv.org/abs/1603.06560) (본 세션 미검증); ASHA = 비동기 SH로 대규모 병렬에서 straggler 대기 제거 — [arXiv 1810.05934](https://arxiv.org/abs/1810.05934) (본 세션 미검증); BOHB = Hyperband의 무작위 샘플링을 fidelity별 TPE형 KDE 모델로 대체 — [arXiv 1807.01774](https://arxiv.org/abs/1807.01774) (본 세션 미검증)
- [기초] DEHB (Awad et al., IJCAI 2021): Hyperband + differential evolution. 자기 벤치마크에서 "consistently the best or at worse, comparable to Dragonfly" — [arXiv 2105.09821](https://arxiv.org/pdf/2105.09821)
- [기초] DyHPO (Wistuba et al., NeurIPS 2022): 매 HPO step마다 어떤 config를 얼마나 더 학습할지 동적으로 정하는 BO(deep kernel GP + learning curve 임베딩). 50개 데이터셋에서 SOTA 대비 유의한 우위 보고, 보충자료 NAS-Bench-201/TaskSet에서 DEHB 포함 baseline 대비 우세 — [arXiv 2202.09774](https://arxiv.org/pdf/2202.09774v2.pdf), [NeurIPS 2022 supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/57b694fef23ae7b9308eb4d46342595d-Supplemental-Conference.pdf)
- [기초/2023] PriorBand (Mallik et al., NeurIPS 2023): 전문가 prior(사용자가 좋다고 믿는 config 분포) + 저비용 proxy(낮은 fidelity)를 결합한 Hyperband 확장. 12개 벤치마크에서 최상위 랭크 보고. baseline은 Hyperband/BOHB/표준 BO 계열이며 DEHB·DyHPO와의 직접 비교는 확인 못함 — [arXiv 2306.12370](https://arxiv.org/html/2306.12370v1), [NeurIPS 2023 paper](https://proceedings.nips.cc/paper_files/paper/2023/file/1704fe7aaff33a54802b83a016050ab8-Paper-Conference.pdf)
- [기초/2023] LC-PFN (Adriaensen et al., NeurIPS 2023): prior에서 샘플한 1,000만 개 인공 학습곡선으로 사전학습한 transformer(PFN)가 단일 forward pass로 학습곡선 posterior predictive를 근사. MCMC보다 정확하면서 10,000배 이상 빠름. LC-PFN 기반 예측적 early stopping으로 45개 데이터셋에서 2–6배 speed-up — [arXiv 2310.20447](https://arxiv.org/abs/2310.20447v1), [automl.org](https://www.automl.org/lc-pfn/)
- [2024+] ifBO (Rakotoarison et al., ICML 2024, PMLR 235:41982-42008): freeze-thaw BO의 surrogate로 FT-PFN 사용 — 합성 학습곡선 prior만으로 학습한 단일 모델이 in-context로 학습곡선 외삽. 획득함수 MFPI-random(무작위 horizon·threshold의 multi-fidelity PI). 기존 deep GP/deep ensemble surrogate보다 예측이 정확하고 10–100배 빠르며, 3개 DL HPO 벤치마크 계열에서 새 SOTA 보고. 한계: 성능지표·하이퍼파라미터를 [0,1]로 정규화해야 하고 하이퍼파라미터 10개까지 지원 — [arXiv 2404.16795](https://arxiv.org/html/2404.16795v3), [PMLR](https://proceedings.mlr.press/v235/rakotoarison24a.html), 코드 github.com/automl/ifBO
- [2024+] 비동기 multi-fidelity 벤치마킹은 실제 runtime 시뮬레이션이 필요하다는 점을 다룬 AutoML-Conf 2024 논문(“Fast Benchmarking of Asynchronous Multi-Fidelity Optimization on Zero-Cost Benchmarks”) — [arXiv 2403.01888](https://arxiv.org/pdf/2403.01888)

### Inferences
- AutoML 시스템 구현 우선순위(추론): ASHA/Hyperband(구현 쉽고 견고, 병렬 친화) → BOHB/DEHB(모델 기반 샘플링으로 대예산에서 개선) → 학습곡선이 의미 있는 DL 모델이면 ifBO/LC-PFN 기반 early stopping. 탭룰러 GBDT처럼 fidelity가 "데이터 subsample/트리 수"인 경우 low-fidelity 순위 상관이 약할 수 있어 이득이 작을 수 있다(HPOBench 대예산 결과와 일치하는 방향의 추론).
- ifBO의 하이퍼파라미터 ≤10 제한은 CASH급 대형 조건부 공간에 바로 쓰기 어렵다는 뜻.

### Gaps
- DEHB vs DyHPO vs PriorBand vs ifBO를 한 벤치마크에서 비교한 독립 연구: 찾지 못함.
- mf-prior-bench(PriorBand 저자들의 prior 포함 MF 벤치마크) 세부 결과: 확인 못함.

## 3. Meta-learning & warm-start: meta-features, zero-shot HPO, portfolio, transfer HPO(PFNs4BO, OptFormer, Quick-Tune)

### Takeaway
실전 AutoML에서 가장 큰 효과를 내는 메타러닝은 "오프라인 평가 행렬 위 greedy portfolio"다. AutoGluon 1.0은 TabRepo에서 학습한 portfolio를 기본값으로 채택했고, auto-sklearn 2.0도 portfolio + 정책 선택을 쓴다. 메타피처 기반 kNN warm-start는 구세대 방식(auto-sklearn 1.0)이고, 2023+ 흐름은 PFN/transformer surrogate로 넘어가는 중.

### Cited Findings
- [기초/2023–24] TabRepo: 200개 분류·회귀 데이터셋에서 1,310개 모델의 예측·지표를 저장한 저장소. Portfolio learning(= zero-shot HPO)은 서로 보완적인 모델 집합을 greedy로 선택. 학습된 portfolio가 AMLB에서 최고 기존 시스템 대비 win-rate 67%로 모든 현행 시스템을 능가했다고 보고. AutoGluon 1.0이 이 portfolio를 수작업 설정 대신 기본값으로 채택 — [arXiv 2311.02971](https://arxiv.org/html/2311.02971v3)
- TabRepo README: 현 portfolio 선택은 앙상블 효과를 모르는 greedy 방식이며 저자들이 향후 과제로 명시 — [TabRepo GitHub](https://github-redirect.dependabot.com/autogluon/tabrepo) (검색 스니펫 기반)
- [기초] Auto-sklearn 2.0 (Feurer et al., JMLR 2022): 메타학습된 selector가 정책 π ∈ {holdout, CV} × {SH, full budget}을 고르고, 해당 정책용으로 오프라인 구축된 portfolio를 사용. 39개 AMLB 데이터셋으로 평가. portfolio는 학습 과제 전체의 평균 성능을 greedy로 최대화하며, 이후 온라인 평가(BO)를 계속하므로 순수 zero-shot은 아님 — [JMLR v23](https://jmlr.org/papers/v23/21-0992.html), [arXiv 2007.04074](https://arxiv.org/pdf/2007.04074)
- [기초] FLAML zero-shot ("Mining Robust Default Configurations for Resource-constrained AutoML", Microsoft): 선택된 하나 외에는 온라인으로 모델을 학습하지 않는 zero-shot 방식, 기존 AutoML 플랫폼 warm-start에도 효과적 — [arXiv 2202.09927](https://arxiv.org/pdf/2202.09927), [MSR](https://microsoft.com/en-us/research/?p=896484)
- [기초/2023] PFNs4BO (Müller et al., ICML 2023): PFN을 BO surrogate로 사용(in-context learning), HPO-B의 9개 테스트 검색공간(51개 과제), Bayesmark, PD1에서 평가 — [arXiv 2305.17535](https://arxiv.org/pdf/2305.17535)
- [2024+] TabPFN 기반 zero-shot BO 프리프린트(Amazon 호스팅, 동료심사 여부 미확인): HPO-B v3에서 7개 baseline과 동등 이상, HPO-B v3·YAHPO-Gym에서 calibration 양호, PFNs4BO는 입력 18 파라미터 encoder 한계가 있다고 지적 — [Amazon Science PDF](https://cdn.amazon.science/e7/7a/4dab169f494097b728066aea847a/scipub-approval152129-47543814-zeroshot-bayesian-optimization-with-tabpfn-competitive-with-stateoftheart-without-pertask-training.pdf) (저자 주장으로만 취급)
- [기초] HPO-B: transfer 방법(FSBO, RGPE, TST-R, TAF-R)이 HPO-B-v3에서 non-transfer 방법보다 유의하게 우수 — [arXiv 2106.06257](https://arxiv.org/pdf/2106.06257)
- [기초] OptFormer (Chen et al., NeurIPS 2022): Google Vizier 대규모 튜닝 기록으로 학습한 transformer가 정책·함수 예측을 텍스트 시퀀스로 수행 — [arXiv 2205.13320](https://arxiv.org/abs/2205.13320) (본 세션 미검증)
- [2024+] Quick-Tune (Arango et al., ICLR 2024): 사전학습 모델 선택 + fine-tuning 하이퍼파라미터를 meta-learned multi-fidelity cost-aware BO로 동시 탐색 — [arXiv 2306.03828](https://arxiv.org/abs/2306.03828) (본 세션 미검증; 검색에서 확인 실패)

### Inferences
- 구축 권장(추론): ① 수백 데이터셋 × 수백~수천 config 오프라인 평가 행렬을 만든다(또는 TabRepo/TabArena 재사용) → ② greedy portfolio(앙상블 기준 metric으로) → ③ 남은 예산에 BO/MF 탐색. 이 3단계가 auto-sklearn 2.0과 AutoGluon 1.x의 공통 구조.
- 메타피처 기반 유사도 warm-start는 데이터셋 표현 설계·유지 비용이 크고, portfolio가 이를 대체하는 추세(근거: 위 두 시스템 모두 portfolio 채택).

### Gaps
- OptFormer, Quick-Tune의 2024+ 독립 재현 결과: 확인 못함.
- 메타피처 기반 warm-start vs portfolio의 직접 비교 수치: 이번 조사에서 확인 못함.

## 4. CASH: 조건부 검색공간 처리

### Takeaway
현대 AutoML은 CASH를 "알고리즘 선택을 최상위 categorical 하이퍼파라미터로 두는 계층적(조건부) 공간"으로 풀거나(auto-sklearn/SMAC 방식, Optuna define-by-run), 아예 portfolio + 모델별 독립 탐색 + 앙상블로 CASH 자체를 회피한다(AutoGluon 방식).

### Cited Findings
- [기초] CASH 정식화는 Auto-WEKA에서 시작: 알고리즘 선택을 root 하이퍼파라미터로 두고 SMAC(RF)·TPE로 탐색 — [arXiv 1208.3719](https://arxiv.org/abs/1208.3719) (본 세션 미검증)
- TPE는 tree-structured(조건부) 공간을 위해 설계됐고, Optuna TPESampler는 dynamic search space(define-by-run에서 trial마다 달라지는 공간)를 지원 — [Watanabe TPE 해설](https://arxiv.org/html/2304.11127v4), [Optuna samplers 문서](https://optuna.readthedocs.io/en/latest/reference/samplers/index.html)
- YAHPO Gym은 hierarchical 검색공간을 지원하며, 조건부 공간이 최대 39차원·조건부 파라미터 최대 36개 — [arXiv 2109.03670](https://arxiv.org/pdf/2109.03670), [TabPFN-BO 프리프린트](https://cdn.amazon.science/e7/7a/4dab169f494097b728066aea847a/scipub-approval152129-47543814-zeroshot-bayesian-optimization-with-tabpfn-competitive-with-stateoftheart-without-pertask-training.pdf)
- Bischl et al. 리뷰는 HPO를 ML 파이프라인과 결합하는 방법, 알고리즘별 권장 검색공간(부록)을 제공 — [arXiv 2107.05847](https://arxiv.org/abs/2107.05847), [WIREs 2023 PDF](https://epub.ub.uni-muenchen.de/108819/1/WIREs_Data_Min___Knowl_-_2023_-_Bischl_-_Hyperparameter_optimization__Foundations__algorithms__best_practices__and_open.pdf)
- AutoGluon 1.0은 TabRepo portfolio(모델 패밀리별 config 목록)를 기본값으로 사용 — [arXiv 2311.02971](https://arxiv.org/html/2311.02971v3)

### Inferences
- GP는 조건부·범주형 공간에서 커널 설계가 까다로워 CASH의 최상위 루프에는 RF-SMAC 또는 TPE가 자연스럽다(추론). 대안: 모델 패밀리별로 공간을 분리하고 패밀리마다 GP/TPE를 따로 돌린 뒤 bandit으로 예산 배분.

### Gaps
- 2024+ CASH 전용 신규 알고리즘의 벤치마크 비교: 이번 조사에서 찾지 못함.

## 5. LLM 기반 HPO(LLAMBO, LLM-as-optimizer): BO를 이기나?

### Takeaway
증거는 엇갈리며 "소예산·초기 단계 warm-start에서는 경쟁력, 고정 검색공간에서 충분한 예산이면 고전 방법(TPE, CMA-ES)이 우세, 하이브리드(LLM + 고전 최적화기)가 가장 좋다"가 현재 가장 방어 가능한 요약이다. 추론 비용은 BO보다 훨씬 크다.

### Cited Findings
- [2024+] LLAMBO (Liu et al., ICLR 2024): BO를 자연어로 프레이밍, fine-tuning 없이 in-context로 zero-shot warm-start, surrogate 모델링, 후보 샘플링을 강화. 특히 관측이 적은 초기 단계에서 효과. 한계: 계산 비용이 전통 BO보다 훨씬 크고 LLM 선택에 결과가 크게 좌우됨(실험은 GPT-3.5) — [arXiv 2402.03921](https://arxiv.org/abs/2402.03921v2), [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/84b8d9fcb4e262fcd429544697e1e720-Abstract-Conference.html)
- [2024+] LLAMBO 재현 연구(arXiv 2511.18891, 2025-11): 주요 주장을 대체로 확인. 단, discriminative surrogate는 단일 과제 회귀기로서 GP/SMAC보다 약하며, LLM이 주는 cross-task 의미 prior 덕분에 이득을 봄 — [arXiv 2511.18891](https://arxiv.org/abs/2511.18891v1)
- [2024+] Zhang et al. "Using LLMs for HPO"(arXiv 2312.04528): 예산이 제한된 설정(알고리즘당 10회 평가)에서 LLM(GPT-4 Turbo)이 HPOBench에서 random search·SMAC 기반 BO와 비슷하거나 더 나음 — [arXiv 2312.04528](https://arxiv.org/html/2312.04528v2)
- [2024+] SLLMBO (arXiv 2410.20302): GPT-3.5/GPT-4o/Claude-3.5-Sonnet/Gemini-1.5-Flash를 BO와 비교, 순수 LLM 방식의 한계를 보완하는 LLM-TPE 하이브리드 sampler 제안 — [arXiv 2410.20302](https://arxiv.org/html/2410.20302v2)
- [2026] Ferreira et al. (arXiv 2603.24647): 9개 HPO 방법을 동일 24시간 예산·3 seed로 비교. 고정 검색공간에서는 CMA-ES·TPE 같은 고전 방법이 LLM 에이전트를 일관되게 능가(OOM 회피가 탐색 다양성보다 중요). LLM이 학습 코드를 직접 수정하게 하면 격차가 줄지만 여전히 최고 고전 방법에 못 미침. LLM + 고전 최적화 하이브리드가 최고, 0.8B 모델로도 충분 — [arXiv 2603.24647](https://arxiv.org/html/2603.24647v5)
- [2026] LLMSYS-HPOBench: 실제 LLM 시스템 튜닝용 벤치마크, baseline에 random search, BOHB, SMAC, HEBO 포함 — [arXiv 2605.08305](https://arxiv.org/pdf/2605.08305)

### Inferences
- AutoML 시스템에 LLM을 넣는다면 "최적화기 대체"가 아니라 (a) 초기 config 제안/검색공간 설계, (b) TPE/BO 샘플러에 후보 주입하는 하이브리드 형태가 증거에 맞는다(추론).

### Gaps
- 위 비교들은 대부분 abstract/스니펫 수준으로 확인. 세부 수치(평균 순위, regret)는 원문 미열람으로 확인 못함.

## 6. 벤치마크: HPOBench, YAHPO Gym, HPO-B, LCBench, mf-prior-bench

### Takeaway
벤치마크 선택이 결론을 바꾼다. tabular 벤치마크는 방법 순위를 편향시킬 수 있어 surrogate 벤치마크(YAHPO)가 권장되고, multi-fidelity 이득은 예산 크기에 크게 의존하며(HPOBench), transfer 방법은 HPO-B에서 일관되게 우세하다.

### Cited Findings
- HPOBench: 재현 가능한 multi-fidelity 벤치마크 모음. 소예산에서는 MF 최적화기가 큰 speedup, 대예산에서는 MF 이점 감소 — [arXiv 2109.06716](https://arxiv.org/pdf/2109.06716)
- YAHPO Gym (LMU): tabular 벤치마크가 HPO 방법 순위를 편향시킬 수 있고 surrogate 벤치마크는 덜하다고 주장. 14개 collection, 2–38개 하이퍼파라미터, multi-fidelity·multi-objective·hierarchical 공간 지원 — [arXiv 2109.03670](https://arxiv.org/pdf/2109.03670)
- HPO-B: OpenML 기반 176개 검색공간 × 196개 데이터셋, 640만 평가. transfer 방법이 non-transfer보다 HPO-B-v3에서 유의하게 우수 — [arXiv 2106.06257](https://arxiv.org/pdf/2106.06257)
- Syne Tune은 tabulated/surrogate 벤치마크용 simulator backend로 분산 비동기 HPO를 대규모로 평가 — [PMLR v188 Syne Tune](https://proceedings.mlr.press/v188/salinas22a.html)
- 비동기 MF 방법의 zero-cost 벤치마크 평가에는 runtime 시뮬레이션 wrapper가 필요 — [arXiv 2403.01888](https://arxiv.org/pdf/2403.01888)

### Inferences
- 자체 AutoML의 HPO 모듈 평가 시 YAHPO(조건부·MF) + HPO-B(transfer) + 자체 탭룰러 데이터(AMLB/TabArena) 조합이 커버리지가 넓다(추론).

### Gaps
- LCBench 세부(데이터셋 수 등)와 mf-prior-bench 결과: 이번 세션에서 1차 출처 확인 못함.

## 7. 2025–2026 실무 라이브러리: Optuna, SMAC3, Ray Tune, Syne Tune, NePS, HEBO, Ax

### Takeaway
범용 기본값은 Optuna(5.0에서 multivariate TPE + constant liar 기본, GPSampler stable). 학술적 최신 MF/prior 기법은 NePS(automl.org), 대규모 비동기 MF·벤치마킹은 Syne Tune, 고비용 연속 BO는 BoTorch/Ax, 조건부·알고리즘 구성은 SMAC3, 소수 trial 블랙박스는 HEBO.

### Cited Findings
- Optuna 릴리스 이력: AutoSampler(OptunaHub, 문제에 맞춰 내장 sampler 자동 선택) 4.1.0 도입; GPSampler 제약(constraints_func) 4.2.0, 다목적 4.4.0, PyTorch 배칭 기반 multi-start 획득함수 최적화로 대폭 가속 4.6.0, constant liar 병렬화 4.8.0; 4.9.0 2026-06-01; v5 RC 2026-08-03 — [newreleases 4.1.0](https://newreleases.io/project/pypi/optuna/release/4.1.0), [4.2.0](https://newreleases.io/project/pypi/optuna/release/4.2.0), [4.4.0](https://newreleases.io/project/pypi/optuna/release/4.4.0), [4.6.0](https://newreleases.io/project/pypi/optuna/release/4.6.0), [4.8.0](https://newreleases.io/project/pypi/optuna/release/4.8.0), [PyPI](https://pypi.org/pypi/optuna)
- AutoSampler의 다목적·제약 최적화용 선택 규칙 완성(관련 블로그 2025-10-28) — 검색 스니펫 기반, 구체 규칙 원문 확인 못함 — [Optuna samplers 문서](https://optuna.readthedocs.io/en/latest/reference/samplers/index.html)
- Optuna 5.0: GPSampler stable 승격 + 실행 중 trial을 고려하는 MC q-batch 획득함수; 단일목적 기본 multivariate TPE + constant_liar; 다목적 기본 TPESampler; 파라미터 중요도 기본이 f-ANOVA → PED-ANOVA — [newreleases 5.0.0](https://newreleases.io/project/pypi/optuna/release/5.0.0), [aicybr(2차)](https://aicybr.com/blog/optuna-5-rustuna-0-1-release-guide)
- Optuna 5.0 정식 출시 날짜는 PyPI에 5.0.0 파일이 있으나 이번 조사에서 정확한 날짜 확인 못함 — [PyPI](https://pypi.org/pypi/optuna)
- Syne Tune (AWS, AutoML-Conf 2022): 20개 이상 방법(multi-fidelity, 제약, 다목적, transfer learning, cost-aware, PBT), 동기/비동기 MF 최적화기를 동일 구현으로 제공해 구현 편향 제거, simulator backend — [PMLR v188](https://proceedings.mlr.press/v188/salinas22a.html), [GitHub](https://www.github.com/awslabs/syne-tune)
- NePS (automl.org, PyPI `neural-pipeline-search`): HPO + NAS, context-free grammar 아키텍처 공간, fidelity 파라미터 지정 시 MF 방법 사용, searcher 미지정 시 자동 선택. 문서가 "early-stage, API 변경 가능"이라고 명시. PriorBand는 Hyperband 및 BO 확장에 대한 전문가 prior 인터페이스 — [NePS docs](https://automl.github.io/neps/latest), [PyPI](https://pypi.org/project/neural-pipeline-search/), [automl.org](https://www.automl.org/?p=5351)
- HEBO: NeurIPS 2020 BBO 챌린지 우승 제출본을 포함한 PyPI 패키지 — [PyPI HEBO](https://pypi.org/project/HEBO/0.3.2)
- BoTorch: LogEI 계열(qLogNEI 등) 구현 — [BoTorch docs](https://pytorch.org/botorch/api/_modules/botorch/acquisition/logei.html)

### Inferences
- 신규 AutoML 구축 권장 스택(추론): Optuna(5.x)를 오케스트레이션·기본 sampler로, 필요 시 BoTorch 기반 GPSampler 혹은 Ax를 고비용 단계에, DL 모델의 학습곡선 기반 early stopping은 NePS/ifBO 계열을 실험적으로. 대규모 클러스터 병렬은 Ray Tune(ASHA 스케줄러) 또는 Syne Tune.
- NePS는 연구 최신 기법 접근성이 장점이나 "early-stage" 명시로 프로덕션 안정성은 Optuna보다 낮다고 보는 것이 합리적.

### Gaps
- Ray Tune, Ax의 2025–2026 버전 변화와 성숙도: 이번 세션에서 1차 출처 확인 못함.
- NePS가 ifBO를 기본 searcher로 포함하는지: 확인 못함.
- SMAC3 최신 버전(2.x) 기능·유지보수 현황: 확인 못함.
