# Tabular Foundation Models & Modern Deep Tabular Models in AutoML (2024–2026)

> 조사 기준일: 2026-12-22. 수치 대부분은 모델 개발사/AutoGluon 팀의 자체 벤치마크이며, 독립 재현 여부는 별도 표시. 일부 페이지는 WebFetch(요약 모델)를 거쳐 읽었으므로 핵심 수치는 원문 재확인을 권장.

## Q1. TabPFN 계열 (v2 → 2.5 → 2.6 → 3 → 3.5 → 4): 구조, prior, 한계, 라이선스

### Takeaway
TabPFN은 합성 prior(구조적 인과 모델 기반)로 사전학습한 in-context learning 트랜스포머로, 2025년 v2(≤10K rows)에서 2026년 3.x(≤1M rows), 4(API 전용, ≤10M rows)로 빠르게 확장됐다. 단 2.5 이후 가중치는 모두 **비상업 라이선스**여서 상용 AutoML 파이프라인에 기본 탑재하기 어렵다.

### Cited Findings
- 버전별 공식 제한(Prior Labs docs 표):
  - TabPFNv2 (Nature, 2025): 최대 10,000 rows / 500 cols / 10 classes, Prior Labs License(Apache 2.0 + attribution 요구) — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - TabPFN-2.5 (arXiv, 2025-11): 100,000 rows / 2,000 cols / 10 classes, TABPFN-2.5 License v1.1, 비상업 가중치. "Plus"는 텍스트 처리 추가 — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - TabPFN-2.6 (2026-04): 2.5와 같은 아키텍처·제약, 벤치마크 성능 개선, OSS v7.0.0–v7.1.x 기본값, 비상업 — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - TabPFN-3 (arXiv, 2026-05): Base/Plus 1,000,000 rows (Thinking 200,000), 2,000 cols, 160 classes, 비상업 가중치; 수치/범주/결측 네이티브 처리, Plus는 텍스트 — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - TabPFN-3.5 (기술 보고서, 2026-09): 1,000,000 rows / 최대 20,000 cols(권장 6,000), 160 초과 다중클래스 확장, 비상업; non-IID 데이터에서 가장 크게 개선, Fast 변형 최대 6× 빠름 — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - TabPFN-4 (기술 블로그, 2026): 10,000,000 rows / 23,000 cols / 160 classes, **로컬 가중치 미제공(API 전용)**; 행 가중치·라벨 신뢰도 입력, KV 캐싱 — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - "Thinking for Timeseries"(2026-12, API 전용, 1–1,024 step 예측) — [Prior Labs docs](https://docs.priorlabs.ai/models)
  - 행·열 최대치는 동시에 달성 가능하다는 보장이 없음; 코드는 `tabpfn` 9.0.0부터 Apache 2.0 — [Prior Labs docs](https://docs.priorlabs.ai/models)
- TabPFN-2.5 구조 변화(v2 대비): 레이어 12→18(회귀)/24(분류), feature group 크기 2→3, 회귀 인코더를 2층 MLP로, 64개의 학습된 "thinking" rows 추가. feature/sample 이중(dual) attention, train/test context 캐싱, positional feature embedding은 v2와 동일 — [TabPFN-2.5 arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- TabPFN-2.5 prior: 더 넓은 합성 prior(더 풍부한 분포·더 큰 데이터셋). Real-TabPFN-2.5는 43개 실데이터(OpenML/Kaggle, TabArena 등과 중복 제거)로 추가 fine-tune — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- TabPFN-2.5 권장 상한 50K rows × 2K features(v2 대비 데이터 셀 약 20배), 상한은 엄격하지 않으며 TabArena에서 100K rows까지 결과 보고; H100에서 ~160K×500 탐색 실행 — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2). 모델 카드도 50,000 포인트/2,000 features 초과 시 성능 저하 가능 경고 — [HF model card](https://huggingface.co/Prior-Labs/tabpfn_2_5)
  - 주의: docs 표는 2.5 최대 100,000 rows, 논문·모델카드는 "권장 50K". 두 수치는 "권장 vs 허용 상한"의 차이로 보임.
  - 라이선스 버전 표기 불일치: 논문 v1.0, docs/모델카드 v1.1 — [arXiv](https://arxiv.org/html/2511.08667v2), [docs](https://docs.priorlabs.ai/models)
- TabPFN-2.5 Distillation engine: 데이터셋별 MLP(TabPFN-as-MLP) 또는 트리 앙상블(TabPFN-as-TreeEns)로 증류해 ICL 없이 저지연·저메모리 추론; 10K rows 이하 내부 벤치마크에서 튜닝된 트리 모델보다 여전히 우수(원본 대비 일부 손실) — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- TabPFN-2.5 라이선스: 연구·테스트·내부 평가용, 상업/프로덕션(제품, 고객 납품물, 상업적 의사결정 포함)은 Commercial Enterprise License 필요, 상업 사용은 클라우드 API로도 가능 — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- TabPFN-3: 기술 보고서(2026-05-13 제출)는 최대 1M training rows·200 features에서 8시간 튜닝된 GBDT 기준선을 이긴다고 주장(개발사 자체 결과); 축소된 KV cache + row-chunking으로 단일 H100에서 1M rows, TabPFN-2.5 대비 최대 20× 빠름 — [TabPFN-3 arXiv 2605.13986](https://arxiv.org/abs/2605.13986), [HF tabpfn_3](https://huggingface.co/Prior-Labs/tabpfn_3) (검색 스니펫 기반, 본문 미정독)

### Inferences
- v2→3.5 흐름은 "작은 데이터 전용"이라는 TFM의 약점을 행 수 측면에서 빠르게 해소하는 중이다. 다만 성능 우위가 큰 쪽은 여전히 개발사 자체 벤치마크이며, 1M rows급 독립 검증은 이번 조사에서 확인하지 못했다.
- 상용 AutoML 관점에서 실질적 분기점은 라이선스: 상업적으로 자유로운 TabPFN 가중치는 v2(RealTabPFN-2)까지.

### Gaps
- TabPFN v2 Nature 원문(https://www.nature.com/articles/s41586-024-08328-6)은 로그인 리다이렉트로 직접 확인 못함. 사전학습 합성 데이터셋 개수(기억상 ~1억 3천만 개 SCM 기반 데이터셋)와 "4시간 튜닝 앙상블 대비" 헤드라인 수치는 **확인 못함**.
- TabPFN-3.5 / TabPFN-4의 독립 벤치마크·논문: 확인 못함 (docs 표만 확인).
- Fine-tuning API/방법의 상세(학습률, 데이터 요구량): 확인 못함.

## Q2. 기타 Tabular FM: TabICL/TabICLv2, Mitra, TabDPT, LimiX, TabFM(Google), Nori, CARTE, TabFlex 등

### Takeaway
2025–2026 경쟁 구도는 (1) 합성 prior 다양화(Mitra, TabICLv2, TabFM), (2) 실데이터 사전학습(TabDPT), (3) 대규모 행 확장(TabICLv2, TabPFN-3)으로 나뉜다. 상업적으로 쓸 수 있는 오픈 모델(TabICLv2 BSD-3, TabDPT/Mitra/Nori Apache-2.0)이 AutoGluon의 기본 `extreme` 프리셋을 구성한다.

### Cited Findings
- **TabICLv2** (Qu, Holzmüller, Varoquaux, Le Morvan; arXiv 2602.11139, 2026-02; ICML 2026): 새 합성 데이터 생성기, 장문 시퀀스 사전학습 없이 대규모로 일반화하는 "scalable softmax" attention, AdamW→Muon 옵티마이저. 튜닝 없이 TabArena·TALENT에서 (튜닝·앙상블·실데이터 fine-tune된) RealTabPFN-2.5를 능가하고 더 빠르다고 주장; 50GB 미만 GPU 메모리로 백만 행 규모 처리; 추론·사전학습·합성데이터 생성 코드 공개 — [arXiv 2602.11139](https://arxiv.org/abs/2602.11139), [PMLR v306](https://proceedings.mlr.press/v306/qu26a.html)
  - AutoGluon 기준 제한: 500,000 rows / 2,000 features / 클래스 제한 없음, BSD-3-Clause — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
  - 후속: Localized TabICLv2(arXiv 2608.16429)는 테스트 포인트별 k-NN 컨텍스트만 사용해 추론 비용 절감, fine-tune 시 TabArena 분류에서 Full 대비 98.64% 정확도 유지 주장 — [arXiv 2608.16429](https://arxiv.org/pdf/2608.16429) (검색 스니펫만 확인)
- **TabICL (v1)**: 2025-02, 500K rows / 2,000 features, BSD-3 — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html). TabArena에서는 분류 ~36개 데이터셋(≤100K rows, ≤500 features)에서만 평가 — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
- **Mitra** (Amazon, arXiv 2510.21204, NeurIPS 2025): 다양성·차별성·실데이터 성능 기준으로 고른 합성 prior 혼합으로 사전학습, TabPFNv2·TabICL 대비 일관된 우위 주장 — [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/177d68f4adef163b7b123b5c5adb3c60-Abstract-Conference.html), [Amazon Science blog](https://www.amazon.science/blog/mitra-mixed-synthetic-priors-for-enhancing-tabular-foundation-models). 분류·회귀, zero-shot·fine-tuning, GPU·CPU 지원, Apache-2.0 가중치 — [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html). 제한 10K rows / 500 features / 10 classes, <5K samples·<100 features에서 가장 강함, "newer models have since overtaken it" — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
  - Mitra-v2 기술 보고서(arXiv 2609.04540) 존재 — [arXiv](https://arxiv.org/pdf/2609.04540) (내용 확인 못함)
- **TabDPT** (Layer 6, arXiv 2410.18164, NeurIPS 2025): 합성 대신 **실데이터로 사전학습**, 모델/데이터(셀 수) 확대 시 power law로 예측 가능한 개선 — [arXiv 2410.18164](https://arxiv.org/abs/2410.18164). 100K rows / 2,500 features / 160 classes, Apache-2.0 — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html). TabArena 초기판에서는 기본 설정으로만 평가 — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
  - **TabDPT-Turbo** (2026-06): 100K rows / feature 제한 없음 / 160 classes, Apache-2.0, TabArena에 meta-learned — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
- **LimiX** (Stable AI·Tsinghua, arXiv 2509.03505): 정형 데이터를 변수·결측의 결합분포로 보고 하나의 모델로 다수 tabular 과제 처리, LimiX-16M/2M, Apache 2.0, LDM 스케일링 법칙 연구; 후속 LimiX-2M(arXiv 2606.04485, ICML 2026)은 low-rank collapse·attention 병목 완화 — [arXiv 2509.03505](https://arxiv.org/abs/2509.03505), [PMLR LimiX-2M](https://proceedings.mlr.press/v306/wang26kw.html). AutoGluon FM 표에는 없음 — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
- **TabFM (Google Research, 2026-06-30)**: TabPFN·TabICL 하이브리드 — 행/열 교차 attention으로 feature 표현 → 각 행을 단일 벡터로 압축 → 압축 행 위에서 ICL 트랜스포머. SCM 기반 합성 테이블 수억 개로 학습. TabFM-Ensemble은 cross/SVD feature + 32-way NNLS 가중 앙상블 + Platt scaling. BigQuery `AI.PREDICT`로 SQL에서 zero-shot 사용 가능 — [Google Research blog](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/). AutoGluon에서는 비상업 라이선스, 10 classes — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html). TabFM-Auto(arXiv 2609.37989)는 TabArena 분류에서 AutoGluon 1.5 extreme 위 1위 주장(프리프린트) — [arXiv 2609.37989](https://arxiv.org/pdf/2609.37989) (스니펫만 확인)
- **Nori** (2026-06, AutoGluon): 회귀 전용, 50K rows, Apache-2.0, TabArena에 meta-learned; 더 큰 Nori-30M 체크포인트 — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
- **Causilo** (2026-09): AutoGluon 표에 비상업 라이선스로 등재 — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html) (그 외 정보 확인 못함)

### Inferences
- "합성 prior만" vs "실데이터 사전학습"의 대결은 혼합으로 수렴 중(RealTabPFN-2.5의 실데이터 fine-tune, TabDPT의 실데이터, Nori/TabDPT-Turbo/TabICLv2의 TabArena meta-learning). 이 경우 TabArena 자체가 학습 신호로 쓰이므로 **벤치마크 누수 위험**을 고려해야 한다(AutoGluon 문서가 "meta-learned on TabArena"라고 명시).

### Gaps
- **CARTE**(그래프 기반, 문자열 컬럼 임베딩, 2024; 구버전), **TabFlex**(선형 attention으로 대규모 확장, 2025): 이번 조사에서 1차 출처 확인 못함.
- TabFM의 구체적 Elo 수치, 행/feature 한계: 블로그 본문에 없음(그림에만 있음) — 확인 못함.

## Q3. 강력한 딥 tabular 베이스라인: RealMLP, TabM, ModernNCA, FT-Transformer, ExcelFormer

### Takeaway
튜닝 + post-hoc 앙상블 조건에서는 RealMLP·TabM이 GBDT와 대등하거나 앞선다(TabArena). 단 추론 비용이 크고, 앙상블 없이 단일 설정으로는 CatBoost에 밀린다. FT-Transformer·ExcelFormer는 최신 벤치마크 상위권에서 언급되지 않는다.

### Cited Findings
- TabArena(초기판): 일반 튜닝 시 CatBoost 1위; post-hoc 앙상블 후 TabM, LightGBM, RealMLP가 상위 3개. 각각 앙상블 없으면 CatBoost 아래. "peak performance requires post-hoc ensembling". 튜닝+앙상블 시 딥러닝 ≥ GBDT — [TabArena arXiv 2506.16791](https://arxiv.org/html/2506.16791v4)
- 같은 논문의 표: RealMLP (T+E) ≈ 1569 Elo, TabM (T+E) ≈ 1552; 튜닝만 한 RealMLP ≈ 1349, TabM ≈ 1455 (논문 버전 수치, 라이브 리더보드와 다를 수 있음) — [TabArena PDF v3](https://arxiv.org/pdf/2506.16791v3.pdf)
- 효율: tuned EBM/CatBoost가 추론 시간 측면에서 강하고, 다음 Pareto 개선은 TabM ~15×, RealMLP ~100× 추론 시간 비용. RealMLP는 25개 이상 설정 앙상블 후에야 GBDT 추월 — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
- AutoGluon 1.4: RealMLP·TabM이 weighted ensemble에서 boosted trees를 약간 앞섬, 대신 학습·추론 느림 — [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html)
- TALENT(300+ 데이터셋): ModernNCA는 CatBoost와 대등, 기존 딥 모델보다 분류·회귀 모두 우위(원저자) — [ModernNCA arXiv 2407.03257](https://arxiv.org/pdf/2407.03257), [TALENT 연구 2407.00956](https://arxiv.org/html/2407.00956). 제3자 재실행(arXiv 2610.10317)에서는 tuned TabM이 Elo 최고, ModernNCA가 평균 순위 근소 우위, RealMLP는 약간 뒤 — [arXiv 2610.10317](https://arxiv.org/pdf/2610.10317) (스니펫 기반)

### Inferences
- AutoML에서 딥 모델의 가치는 "단독 최고 성능"보다 **앙상블 다양성 제공**에 있다.
- FT-Transformer·ExcelFormer는 2025–2026 주요 AutoML 프리셋(AutoGluon 1.4–1.6)에 포함되지 않음 → 사실상 구세대 베이스라인으로 판단(추론).

### Gaps
- FT-Transformer, ExcelFormer의 TabArena/TALENT 최신 순위: 확인 못함.
- TabM/RealMLP의 원 논문(ICLR 2025 / NeurIPS 2024) 세부 수치: 이번 조사에서 직접 확인 안 함.

## Q4. 벤치마크 결과: FM이 GBDT/AutoML을 이기는 곳과 지는 곳

### Takeaway
2025년까지는 "FM은 소규모(≤10K) 데이터에서 압도, 그 이상에서는 미적용/열세"가 정설이었다. 2026년에는 TabICLv2·TabPFN-3·TabFM이 100K–1M행까지 확장하며 단일 FM이 AutoML 앙상블에 근접·추월한다는 보고가 나왔지만, 대부분 개발사 자체 벤치마크다. 중규모(10K–100K)에서는 피처 엔지니어링된 GBDT가 여전히 경쟁력이 있다.

### Cited Findings
- TabArena 구성: 51개 데이터셋(1,053개 후보에서 선별), 학습셋 500–250,000 rows, IID 분류·회귀; 모델당 기본 11 + 랜덤 200 설정, 8-fold 내부 CV, Elo(기본 RF=1000) — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
- TabPFNv2 호환 데이터셋(~33개)에서 TabPFNv2가 큰 차이로 우위, 튜닝+앙상블 TabPFNv2는 AutoGluon도 능가; "FM은 소규모 데이터에서 튜닝 없이도 뛰어남" — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
- AutoGluon 1.4: TabPFNv2·TabICL은 일부 데이터셋에만 적용 가능하지만 해당 범위에서 매우 강함; 추론 시간 큼; TabPFNv2가 1위 하려면 튜닝/앙상블 필요 — [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html)
- TabPFN-2.5(개발사): TabArena-Lite 분류(≤10K rows, ≤500 features)에서 기본 설정 단일 forward pass로 AutoGluon 1.4 extreme(4h) 능가; 기본 XGBoost 대비 승률 100%(소·중규모 분류), 87%(≤100K rows, 2K features), 85%(회귀). 전체 TabArena에서 AG 1.4와 대등. **회귀는 튜닝 의존도가 높고**, 기본 회귀는 소·중규모에서 tuned AG보다 약함 — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- AutoGluon 1.5 (TabArena 중규모 10K–100K, 15개 데이터셋): TabPrep-LightGBM(T+E) 1787 Elo로 RealTabPFN-2.5를 ~100 Elo 앞서며 8 CPU 코어에서 3× 빠르게 학습 — [AutoGluon 1.5 notes](https://auto.gluon.ai/stable/whats_new/v1.5.0.html)
- AutoGluon 1.6 표(TabArena-Lite, 51/51 tasks): 1.6 noncommercial 1821 Elo(train 159s, infer 7.0s), TabFM default 1791(613s, 138.4s), 1.6 extreme 1745(137s, 6.2s), 1.5 extreme 4h 1638(3758s, 27.4s), TabPFN-3 default 1632(26s, 2.4s) — [AutoGluon 1.6 notes](https://auto.gluon.ai/dev/_sources/whats_new/v1.6.0.md.txt)
  - 주의: AutoGluon 1.5 노트의 "AG 1.5 Extreme (4h) 1736"과 1.6 노트의 "1.5 extreme 1638"은 Elo 기준(비교군 집합)이 달라 직접 비교 불가 — [1.5](https://auto.gluon.ai/stable/whats_new/v1.5.0.html), [1.6](https://auto.gluon.ai/dev/_sources/whats_new/v1.6.0.md.txt)
- TabICLv2: TabArena·TALENT에서 튜닝 없이 RealTabPFN-2.5 능가(저자) — [arXiv 2602.11139](https://arxiv.org/abs/2602.11139)
- TabArena 평가 방법론: holdout 검증은 모든 모델을 과소평가하고 이미 앙상블된 모델에 유리 → CV 권장 — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
- TabPFN-3.5는 non-IID 데이터에서 가장 크게 개선, Thinking 변형은 grouped/temporal 처리 강화 — [Prior Labs docs](https://docs.priorlabs.ai/models). AutoGluon 1.6은 그룹/시간 데이터를 위한 `validation_structure` 인자 추가 — [AutoGluon 1.6 notes](https://auto.gluon.ai/dev/_sources/whats_new/v1.6.0.md.txt)

### Inferences
- 약점 영역 정리: (a) 대규모 n — 2026년에 상당히 해소됐으나 독립 검증 부족, (b) 회귀 — TabPFN-2.5 자체 보고에서도 튜닝 의존, Nori 같은 회귀 전용 FM이 등장한 배경으로 보임, (c) 고차원 — v2 500 → 2.5 2,000 → 3.5 20,000 cols로 확장 중, (d) 시간/분포 이동(non-IID) — TabArena는 IID 중심이라 평가 공백이 있었고 2026년 하반기에야 다뤄지기 시작.
- 벤치마크 포화/누수: TabArena 51개 데이터셋에 여러 모델이 meta-learn·fine-tune되고 있어, TabArena 점수의 일반화 가능성은 점점 의심해야 한다.

### Gaps
- 1M행 규모·non-IID 데이터에서 FM vs GBDT의 **독립** 벤치마크: 확인 못함.
- 현재 tabarena.ai 라이브 리더보드 수치: 직접 확인 못함.

## Q5. AutoML 통합: AutoGluon 1.3→1.6, 앙상블 멤버, 메타러닝, 기타 활용

### Takeaway
AutoGluon이 통합을 주도한다: 1.4(2025)에서 TabPFNv2·TabICL·Mitra·TabM·RealMLP를 담은 `extreme` 프리셋, 1.5에서 단일 고정 포트폴리오 + 상업 친화 라이선스, 1.6에서 Nori·TabICLv2·TabDPT-Turbo + TabPrep-LightGBM 기반 `extreme`과 TabPFN-3를 더한 `noncommercial` 프리셋으로 분리. FM은 주로 **앙상블 멤버**로 쓰이고, 증류·피처 생성·포트폴리오 학습에도 활용된다.

### Cited Findings
- **AutoGluon 1.4**: `presets="extreme"`(TabArena 앙상블 기반 포트폴리오: 신규 FM/딥 모델 + CatBoost/LightGBM/XGBoost), **≤30,000 samples에만 적용**, 초과 시 best_quality로 대체; CUDA GPU 필수, 32GB+ VRAM 권장; fit 시 TabPFNv2/TabICL/Mitra 가중치 다운로드; <10K 데이터셋에서 1.3 best_quality 대비 승률 88%, TabArena +290 Elo, "5분 extreme > 4시간 best"; TabPFNv1 제거; `max_rows/max_features/max_classes` 제약 지원; 실험적 기능 — [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html)
- **AutoGluon 1.5** (2025-12 말 추정): RealTabPFN-2.5(TabArena 최강 단일 모델이나 비상업, HF 인증 필요, 프리셋 미포함), RealTabPFN-2(허용 라이선스, TABPFNV2 대신 권장), TabDPT, TabPrep-LightGBM(target mean encoding + feature crossing), EBM 추가. extreme은 데이터 크기와 무관한 단일 고정 포트폴리오, 소규모 데이터 조기 종료, **허용 라이선스 모델만 사용 → 상업용 가능**; 20GB+ VRAM 권장; AG 1.5 Extreme 1736 Elo vs 1.4 Extreme 1675 vs 1.4 Best 1536; 1.4 extreme 대비 학습 시간 절반, 추론 50% 빠름, 승률 70%; TabPFN 텔레메트리 비활성 — [AutoGluon 1.5 notes](https://auto.gluon.ai/stable/whats_new/v1.5.0.html)
- **AutoGluon 1.6**: 신규 Nori, TabPFN-3, TabDPT-Turbo, TabPFN-2.6, TabICLv2. `extreme` = Nori + TabICLv2 + TabDPT-Turbo + TabPrep LightGBM(모두 상업 사용 가능, GPU 있을 때 권장). `noncommercial` = extreme + TabPFN-3. extreme vs 1.5 extreme: 승률 67%, 학습 27× 빠름, 추론 4× 빠름; vs 1.4 best(4h): 승률 84%, 학습 65× 빠름. noncommercial은 TabFM보다 1/4 학습시간, 20× 빠른 추론, 10× 적은 FM 파라미터로 우위. FM GPU 메모리 추정·병렬 bagging fold 예산 반영 — [AutoGluon 1.6 notes](https://auto.gluon.ai/dev/_sources/whats_new/v1.6.0.md.txt)
  - Nori/TabICLv2/TabDPT-Turbo는 "TabArena에 meta-learned"된 FM으로 100,000 samples 미만 데이터셋에 사용 — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
  - FM 행/열/클래스 제한은 fit 제약이며 초과 시 모델을 skip — [AutoGluon FM tutorial](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html)
- **Mitra 단독 사용**: `predictor.fit(train_data, hyperparameters={"MITRA": {}})` — [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html)
- **Post-hoc ensembling의 필수성**: TabArena에서 최고 성능은 post-hoc 앙상블이 필요하며, 모든 모델 앙상블이 단일 모델·AutoGluon 모두 능가 — [TabArena arXiv](https://arxiv.org/html/2506.16791v4)
- **FM 자체의 AutoML화**: TabFM-Ensemble(cross/SVD feature, 32-way NNLS 앙상블, Platt scaling) — [Google blog](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/); TabFM-Auto "self-evolving pipelines" — [arXiv 2609.37989](https://arxiv.org/pdf/2609.37989) (스니펫만)
- **증류(배포용)**: TabPFN-2.5 → MLP/트리 앙상블 증류 — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- **클라우드/DB 통합**: TabFM이 BigQuery `AI.PREDICT`로 제공 — [Google blog](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/); TabPFN-2.5가 Azure AI Foundry·AWS Marketplace에 등재 — [Azure](https://ai.azure.com/catalog/models/TabPFN-2.5), [AWS Marketplace](https://aws.amazon.com/marketplace/pp/prodview-chfhncrdzlb3s)

### Inferences
- 통합 패턴 3가지: (1) 포트폴리오 멤버 + 가중 앙상블(AutoGluon 주류), (2) FM 내부에 경량 AutoML 내장(TabFM-Ensemble, TabPFN tuned/ensembled), (3) 배포용 증류. 직접 설계 시 (1)이 가장 검증된 경로.
- 상용 파이프라인이라면 AutoGluon 1.6 `extreme`(상업 가능 모델만) 구성이 현실적 기준선. TabPFN 2.5+는 라이선스 확보 시에만.
- 1.4→1.6의 "학습 시간 27–65× 단축"은 무거운 HPO를 FM forward pass + meta-learned 포트폴리오로 대체한 결과로 해석됨(추론).

### Gaps
- AutoGluon 1.3의 FM 통합 내역(TabPFNv2가 1.3에서 처음 들어왔는지 등): 확인 못함.
- "AutoTabPFN"(TabPFN extensions의 post-hoc ensemble) 최신 상태: 확인 못함.
- FM을 **HPO surrogate**나 **메타 학습기(meta-learner/stacker)**, **feature engineering 도구**로 쓰는 2025–2026 1차 출처: 이번 조사에서 확인 못함.
- AutoGluon 1.6 정확한 릴리스 날짜: 노트에 미기재, 확인 못함.

## Q6. 실무 비용: GPU, 추론 지연, 메모리

### Takeaway
FM은 사실상 GPU 필수이고(AutoGluon 권장 20–32GB+ VRAM), ICL 특성상 "학습은 빠르고 추론은 느린" 비용 구조다. 2026년 모델은 KV cache·chunking·증류로 이를 크게 줄였다.

### Cited Findings
- AutoGluon 1.4 extreme: CUDA GPU 필수, 32GB+ VRAM 권장, best 대비 추론 느릴 수 있음 — [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html)
- AutoGluon 1.5 extreme: 20GB+ VRAM 권장; RealTabPFN-2/2.5는 GPU 필수, TabDPT는 GPU 권장; 예측 시간 AG 1.5 Extreme 4.031 s/1K rows vs 1.4 Best 2.559 s/1K — [AutoGluon 1.5 notes](https://auto.gluon.ai/stable/whats_new/v1.5.0.html)
- AutoGluon 1.6 TabArena-Lite 추론 시간: 1.6 extreme 6.2s, TabFM default 138.4s, TabPFN-3 default 2.4s (정의된 단위·조건은 원문 확인 필요) — [AutoGluon 1.6 notes](https://auto.gluon.ai/dev/_sources/whats_new/v1.6.0.md.txt)
- TabPFN-2.5: v2보다 크지만 1–2.3× 빠름(전처리 최적화, 큰 feature group, FlashAttention-3, multi-GPU); fitted-model cache는 학습 셀당 GPU ~6.1KB, CPU ~48.8KB(분류) → 소규모 데이터만 적합; CPU 추론은 소규모만; 기본 분류 점수는 보정되지 않음(threshold/temperature 튜닝 필요) — [arXiv 2511.08667](https://arxiv.org/html/2511.08667v2)
- TabPFN-3: 단일 H100에서 1M rows, 2.5 대비 최대 20× 빠름(개발사) — [TabPFN-3 arXiv](https://arxiv.org/abs/2605.13986) (스니펫 기반); TabPFN-3.5 Fast 최대 6× 빠름 — [Prior Labs docs](https://docs.priorlabs.ai/models)
- TabICLv2: 백만 행 규모를 50GB 미만 GPU 메모리로 처리 — [arXiv 2602.11139](https://arxiv.org/abs/2602.11139)
- TabArena: TabPFNv2·TabICL은 큰 추론 시간; RealMLP는 tuned GBDT 대비 ~100× 추론 비용 — [TabArena arXiv](https://arxiv.org/html/2506.16791v4), [AutoGluon 1.4 notes](https://auto.gluon.ai/dev/whats_new/v1.4.0.html)

### Inferences
- 실시간·저지연 서빙에는 원본 FM보다 증류 모델(TabPFN-as-MLP/TreeEns) 또는 GBDT가 적합. 배치 예측·소규모 데이터 분석에는 FM이 비용 대비 효율적.
- 예산 산정 시 FM 추론은 "학습셋 크기 × 테스트셋 크기"에 비례하는 컨텍스트 비용이 있다는 점을 반영해야 함(ICL 구조상 추론; 정량 수치는 모델별로 상이).

### Gaps
- 동일 하드웨어에서 모델별 지연(ms/row)·메모리 표준 비교표: 확인 못함.
- 소비자 GPU(예: 12–16GB)에서의 실사용 한계: 확인 못함.
