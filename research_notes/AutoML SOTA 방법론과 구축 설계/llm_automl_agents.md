# LLM 기반 AutoML / Data-Science Agent (2024–2026)

> 작성일 기준 2026-12-22. 조사 범위: 에이전트 구조, 벤치마크, 비용, 실패 모드, classical AutoML과의 비교·결합.
> 표기: [2024]는 오래된 결과. "(snippet)"은 검색 스니펫/초록 수준에서만 확인했고 본문은 읽지 못한 항목.

## Q1. 주요 에이전트의 core loop 설계 (search / memory / tool use / debugging)

### Takeaway
2024년의 "단일 ReAct 루프"에서 2025–2026년에는 (a) 코드 솔루션 트리/집단 위 탐색(AIDE → AIRA-dojo, ML-Master, MLEvolve), (b) 연구자/개발자 역할 분리(R&D-Agent), (c) 웹 검색 + ablation 기반 국소 수정(MLE-STAR), (d) 다중 저장소 병렬 후보 + 매니저(AIBuildAI), (e) 계층 메모리(ML-Master 2.0)로 진화했다. 공통 요소는 "실행 → 스칼라 검증점수 → 노드 선택 → 개선/디버그 연산자" 루프다.

### Cited Findings
**AIDE (Weco, arXiv 2502.13138, 2025-02; MLE-bench 결과는 2024-10)**
- ML 엔지니어링을 코드 최적화 문제로 보고, 시행착오를 후보 솔루션 공간의 트리 탐색으로 정식화. 유망한 솔루션을 재사용·개선해 compute를 성능으로 바꾼다 — [arXiv 2502.13138](https://arxiv.org/abs/2502.13138)
- 빈 root에서 시작, evaluator가 각 솔루션에 스칼라 점수를 주고, 탐색 정책(단순 hard-coded 규칙)이 다음 개선 대상을 고른다. ReAct처럼 history를 context에 쌓지 않고 전체 이력을 트리로 관리 — [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2502.13138)
- 오픈소스: `pip install aideml` — [GitHub WecoAI/aideml](https://github.com/WecoAI/aideml)

**AIRA / AIRA-dojo (Meta, arXiv 2507.02554, NeurIPS 2025)**
- 에이전트를 "operator(초안/개선/디버그 등)로 후보를 바꾸는 search policy"로 형식화. Greedy, MCTS, Evolutionary 정책과 operator 세트를 바꿔 실험; 두 요소의 상호작용이 성능에 결정적 — [arXiv 2507.02554](https://arxiv.org/abs/2507.02554)
- Greedy 정책은 최고점 노드에 improve operator를 적용 — [arXiv 2507.02554v2](https://arxiv.org/html/2507.02554v2)
- MLE-bench Lite medal rate 39.6% → 47.7%로 SOTA, 최신 AIRA-dojo 재실행 시 55% — [arXiv 2507.02554](https://arxiv.org/abs/2507.02554)
- 후속 AIRA2는 MLE-bench-30에서 보고 (snippet) — [arXiv 2603.26499](https://arxiv.org/pdf/2603.26499)

**R&D-Agent (Microsoft, arXiv 2505.14738)**
- v1(2025-05): Researcher 에이전트는 성능 피드백으로 아이디어 생성, Developer 에이전트는 에러 피드백으로 코드 수정하는 dual-agent 구조. v2는 "decoupled, extensible framework"로 재구성, MLE-bench any-medal 35.1% 보고 — [arXiv 2505.14738](https://arxiv.org/abs/2505.14738?context=cs), [RD-Agent README](https://cdn.jsdelivr.net/gh/microsoft/RD-Agent@main/README.md)
- MSR이 "Reasoning as Gradient: Scaling MLE Agents Beyond Tree Search"라는 후속 연구 페이지를 게시 (snippet, 내용 미확인) — [Microsoft Research](https://www.microsoft.com/en-us/research/?p=1163955)
- 2026: 사례 기반(CBR) 메모리 + 로컬 SLM을 결합한 R&D-Agent 변형 논문 존재 (snippet) — [arXiv 2606.05250](https://arxiv.org/pdf/2606.05250)

**MLE-STAR (Google, arXiv 2506.15692, NeurIPS 2025; blog 2025-08-01)**
- 웹 검색으로 태스크에 맞는 모델을 찾아 초기 솔루션 구성 → ablation study로 성능 영향이 가장 큰 코드 블록(피처 엔지니어링, 앙상블 등) 식별 → 그 블록만 과거 실험을 참고한 계획으로 개선 → 다른 블록으로 반복 — [Google Research blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)
- 앙상블: 검증점수 투표가 아니라 에이전트가 제안한 앙상블 전략으로 여러 후보를 병합, 반복 개선 — [Google Research blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)
- 보조 모듈: traceback 기반 debugging agent, 실행 전 스크립트를 분석하는 data leakage checker, 제공된 데이터 소스를 다 쓰는지 확인하는 data usage checker — [Google Research blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)
- Google ADK 기반 오픈소스, 연구용 — [The Decoder](https://the-decoder.com/?p=26058)

**ML-Master / ML-Master 2.0 (SJTU, arXiv 2601.10402, ICML 2026)**
- 2.0은 장기 과제의 context 관리를 "cognitive accumulation"으로 재정의. Hierarchical Cognitive Caching(HCC): L1 run 내 진화하는 경험, L2 run 내 정제된 지식 요약, L3 태스크 간 영속 prior(warm-start) — [arXiv 2601.10402](https://arxiv.org/abs/2601.10402v1), [ScienceFlow 논문의 정리](https://arxiv.org/pdf/2608.14354)
- MLE-bench 24h 예산에서 medal 56.44%, ML-Master 대비 상대 +92.7% — [arXiv 2601.10402](https://arxiv.org/pdf/2601.10402), [MLE-bench leaderboard](https://github.com/openai/mle-bench)

**AIBuildAI (arXiv 2604.14455, 2026-04)**
- Manager 에이전트 + Designer(웹 검색 포함 전략 제안) / Coder(코드 작성·실행·디버그) / Tuner(짧은 예비 학습 후 유망 설정만 full training) / Setup / Aggregator(최종 best 선택 또는 가중 앙상블) — [arXiv 2604.14455](https://arxiv.org/html/2604.14455)
- 탐색: 태스크당 n=7개 저장소를 서로 다른 모델링 전략으로 시작하는 multi-start local search; 약한 후보는 중단 — [arXiv 2604.14455](https://arxiv.org/html/2604.14455)
- 전용 메모리 모듈 없음; 상태는 각 저장소의 artifact(plan/code/config/results)에 저장. 구조화 지식베이스는 future work — [arXiv 2604.14455](https://arxiv.org/html/2604.14455)

**MLZero / AutoGluon Assistant (AWS, arXiv 2505.13941, NeurIPS 2025)**
- Multi-agent. Perception 모듈이 멀티모달 raw 입력을 context로 변환, 반복 코드 생성에 semantic + episodic memory를 붙여 hallucinated code와 outdated API 지식 감소 — [arXiv 2505.13941](https://arxiv.org/abs/2505.13941)
- 코드: autogluon-assistant 패키지 — [PyPI autogluon-assistant](https://pypi.org/project/autogluon-assistant/)
- 제3자 평가: "AutoGluon을 backbone으로 쓰는 intelligent wrapper" — [arXiv 2602.13937 (iML)](https://arxiv.org/html/2602.13937v1)

**iML (arXiv 2602.13937, 2026-02)**
- Guideline Agent(태스크 분석 + ydata-profiling 기반 실측 프로파일링 → blueprint와 interface contract) → Preprocessing/Modeling Coder 모듈 분리 → Assembler + Debugging Agent가 contract 대비 검증·수리 — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1)

**Agent K (Huawei Noah's Ark, arXiv 2411.03562) [2024-11, v2 이후 개정]**
- v1: tabular/CV/NLP/멀티모달에서 92.5% success, Elo-MMR 기준 5,856명 중 상위 38%, gold 6/silver 3/bronze 7 주장. v2는 "Kolb-Based Experiential Learning..."로 개명, Elo-MMR 1694, gold 9/silver 8/bronze 12 — [arXiv 2411.03562](https://arxiv.org/abs/2411.03562v1), [arXiv 2411.03562v2](https://arxiv.org/pdf/2411.03562v2)
- Kaggle GM Bojan Tunguz가 "Grandmaster급" 주장을 공개 비판; 논문 limitations도 인간 GM과 동등하지 않다고 인정 — [Analytics India Magazine](https://analyticsindiamag.com/ai-features/kaggle-grandmaster-level-agents-are-total-unqualified-bs)

**DS-Agent [2024, ICML]**
- 과거 Kaggle 우승 솔루션 지식베이스에서 사례를 검색·적용하는 case-based reasoning. GPT-4로 development stage 100% success — [ACM DL](https://dl.acm.org/doi/10.5555/3692070.3692738), [Survey arXiv 2510.04023](https://arxiv.org/pdf/2510.04023)

**AutoKaggle [2024]**
- Reader/Planner/Developer/Reviewer/Summarizer 역할의 multi-agent, 시뮬레이션된 Kaggle 환경에서 높은 validation success 보고 (survey 서술) — [Survey arXiv 2510.04023](https://arxiv.org/pdf/2510.04023)

**AutoML-Agent [2024-10, arXiv 2410.02958]**
- 데이터 검색부터 배포까지 full-pipeline multi-agent, retrieval-augmented planning으로 다양한 계획 생성 — [arXiv 2410.02958](https://arxiv.org/pdf/2410.02958)

**Data Interpreter (MetaGPT) [2024]**
- DABench에서 GPT-4o 94.93%, GPT-4 73.55% (2차 출처 표, 원 논문 미확인) — [Survey arXiv 2412.14222](https://arxiv.org/pdf/2412.14222)

### Inferences
- 상위 시스템들은 거의 모두 "후보 집단 + 선택 + 국소 개선 + 마지막 앙상블" 구조로 수렴. 실제로는 classical AutoML의 search + ensembling을 LLM operator로 재구현한 것에 가깝다.
- 메모리 설계(ML-Master 2.0 HCC, DS-Agent CBR, MLZero episodic)는 장시간(12–24h) 실행에서 차이를 만드는 요인으로 보이지만, 메모리 단독 기여를 분리한 공정 비교는 찾지 못했다.

### Gaps
- MLEvolve, Famou-Agent, CAIR MARS, PiEvolve, LoongFlow의 내부 구조: MLEvolve는 "progressive search + experience-driven memory"라는 README 설명만 확인 — [GitHub MLEvolve](https://github.com/InternScience/MLEvolve). 나머지 확인 못함.
- Data Interpreter, AutoKaggle 원 논문의 수치는 직접 확인 못함.

---

## Q2. MLE-bench / MLE-bench Lite 리더보드, 상위 scaffold·모델, compute·비용

### Takeaway
Full MLE-bench(75 competitions) any-medal은 2024-10 AIDE+o1-preview 16.9–17.1% → 2026-03 약 63–64%(Famou-Agent 2.0, AIBuildAI, MARS+)로 상승. Lite(22개)는 상위권이 ~77–80%. 상위권은 Gemini-3-Pro-Preview / Claude-Opus-4.6 / DeepSeek-V3.2 계열. 공식 리더보드는 2026-04-24부터 신규 제출 중단. 1 run 달러 비용은 대부분 공개되지 않았다.

### Cited Findings
- 공식 리더보드 상위 (All / Lite, 24h 별도 표기 없으면 24h) — [openai/mle-bench GitHub](https://github.com/openai/mle-bench):

| Agent | LLM | Lite(Low) | Medium | High | All | 시간 | 날짜 |
|---|---|---|---|---|---|---|---|
| Famou-Agent 2.0 | Gemini-3-Pro-Preview | 80.3 | 64.04 | 42.22 | 64.44 | 24h | 2026-02-23 |
| AIBuildAI | Claude-Opus-4.6 | 77.27 | 61.40 | 46.67 | 63.11 | 24h | 2026-03-06 |
| CAIR MARS+ | Gemini-3-Pro-Preview | 78.79 | 60.53 | 44.44 | 62.67 | 24h | 2026-02-17 |
| MLEvolve | Gemini-3-Pro-Preview | 80.30 | 57.89 | 42.22 | 61.33 | 12h | 2026-02-14 |
| PiEvolve | Gemini-3-Pro(+GPT-5) | 80.30 | 58.77 | 40.0 | 61.33 | 24h | 2026-01-05 |
| ML-Master 2.0 | DeepSeek-V3.2-Speciale | 75.76 | 50.88 | 42.22 | 56.44 | 24h | 2025-12-16 |
| Thesis | gpt-5-codex | 65.15 | 45.61 | 31.11 | 48.44 | 24h | 2025-11-10 |
| CAIR MLE-STAR-Pro-1.5 | Gemini-2.5-Pro | 68.18 | 34.21 | 33.33 | 44.00 | 24h | 2025-11-25 |
| R&D-Agent | gpt-5 | 68.18 | 21.05 | 22.22 | 35.11 | 12h | 2025-09-26 |
| AIRA-dojo | o3 | 55.00 | 21.97 | 21.67 | 31.60 | 24h | 2025-05-15 |
| ML-Master | deepseek-r1 | 48.48 | 20.18 | 24.44 | 29.33 | 12h | 2025-06-17 |
| AIDE [2024] | o1-preview | 35.91 | 8.45 | 11.67 | 17.12 | 24h | 2024-10-08 |
| AIDE [2024] | gpt-4o | 18.55 | 3.06 | 8.15 | 8.63 | 24h | 2024-10-08 |
| OpenHands [2024] | gpt-4o | 12.12 | 1.75 | 2.22 | 4.89 | 24h | 2024-10-08 |
| MLAB [2024] | gpt-4o | 4.55 | 0.00 | 0.00 | 1.60 | 24h | 2024-10-08 |

- "비교 불가(test-set feedback 사용)" 별도 항목: Disarray(Claude-Opus-4.5 + Sonnet-4.5 + GPT-5.2-Codex + Gemini-3-Pro 앙상블) All 77.78%, LoongFlow(Gemini-3-Flash) All 62.66% — [openai/mle-bench](https://github.com/openai/mle-bench)
- 2026-04-24부터 공정성 프로세스 개발을 이유로 신규 제출 미접수 — [openai/mle-bench](https://github.com/openai/mle-bench)
- 표준 설정: seed ≥3, mean ± SEM, 24h, 36 vCPU, 440GB RAM, A10 24GB GPU 1장. Lite = Low 22개, 약 158GB(전체 3.3TB). 일부 competition에 data-prep/leakage 문제 있으나 v2로 미룸 — [openai/mle-bench](https://github.com/openai/mle-bench)
- 원 논문 [2024-10]: o1-preview + AIDE가 16.9% bronze 이상, pass@8에서 34.1%; gpt-4o 8.7%, claude-3.5-sonnet 7.6% — [arXiv 2410.07095](https://arxiv.org/pdf/2410.07095), [ICLR 2025 slides](https://iclr.cc/media/iclr-2025/Slides/30860.pdf)
- 리더보드 외 자체 보고(동일 조건 아님, snippet): AIBuildAI-2 70.7%, AIBuildAI-2.5 73.3%, Pro² Agent 76.0%(48h 예산), Iris 64.9%, ScienceFlow 70.2%, MLEvolve README 65.3%(12h) — [Pro² Agent arXiv 2611.25357](https://arxiv.org/pdf/2611.25357), [GitHub MLEvolve](https://github.com/InternScience/MLEvolve)
- MLE-STAR(Gemini): Lite에서 any medal 63.6%(gold 36%), 기존 최고 baseline 25.8% — [Google Research blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)
- MLZero: Lite에서 gold 6개, 자체 25-task 멀티모달 벤치마크 success 0.92 (+263.6%), 8B LLM으로도 기존 full-size 시스템 능가 주장 — [arXiv 2505.13941](https://arxiv.org/abs/2505.13941)
- 하드웨어 편차: AIBuildAI는 24 vCPU/256GB/A100, AIRA-dojo는 H200, MLEvolve는 H200·12h로 보고 — 서로 다른 조건 — [arXiv 2604.14455](https://arxiv.org/html/2604.14455)
- 비용: AIBuildAI는 달러·토큰 미보고, 다중 sub-agent로 토큰이 늘어난다고만 언급 — [arXiv 2604.14455](https://arxiv.org/html/2604.14455). 리더보드 페이지에도 비용 정보 없음 — [openai/mle-bench](https://github.com/openai/mle-bench)
- 비교적 저비용 사례: iML은 Gemini-2.5-Flash, P100, 5h 한도에서 약 3.5h, 185K tokens, 모델당 약 $0.20. 시간의 85%가 execute-verify-debug — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1)

### Inferences
- 16.9% → 64%의 상승은 scaffold와 base model이 함께 바뀐 결과다. 같은 scaffold에서 모델만 바꾼 비교(R&D-Agent o1-preview 22.4% → o3+GPT-4.1 30.2% → gpt-5 35.1%)를 보면 모델 기여가 상당하다 — [openai/mle-bench](https://github.com/openai/mle-bench)
- Lite 상위권이 77–80%에 몰려 있다. Lite는 사실상 포화 단계로 보이고, 변별력은 Medium/High split에 있다.
- 24h × 75 tasks × 3 seeds 프로토콜은 GPU 시간만 수천 시간이 든다(추정). 자체 시스템 평가는 Lite나 소규모 subset이 현실적이다.

### Gaps
- 상위 시스템의 1 run당 달러/토큰 비용: 확인 못함.
- 리더보드 2026-04 이후 공식 순위 변화: 제출 중단으로 없음. 이후 자체 보고 수치는 검증 안 됨.

---

## Q3. 다른 벤치마크 (DSBench, MLAgentBench, DA-Code 등)

### Takeaway
2024년 벤치마크(DSBench, DA-Code)에서는 최고 에이전트도 30% 안팎이었다. 2025–2026년엔 MLE-bench가 사실상 표준이 됐고, 여러 변형(MLE-bench-30, iML-Bench, Multimodal AutoML Agent Benchmark, DAComp, DARE-bench)이 나왔다.

### Cited Findings
- DSBench [2024]: 466 data analysis + 74 data modeling tasks. 최고 에이전트가 analysis 34.12%, modeling relative performance 34.74% — [OpenReview DSBench](https://openreview.net/pdf?id=DSsSPr0RZJ)
- DA-Code [2024-10]: 최고 LLM 약 30.5%(GPT-4), GPT-4o 29.1; DA-Agent+GPT-4 31.5, completion 99.5% — [arXiv 2410.07331](https://arxiv.org/html/2410.07331v1)
- MLAgentBench: ML 연구 workflow 벤치마크, 13 tasks 표 확인. Success rate 수치는 확인 못함 — [Survey arXiv 2412.14222](https://arxiv.org/pdf/2412.14222)
- MLE-bench 2024 원 리더보드에서 MLAB(MLAgentBench scaffold) + gpt-4o는 All 1.6%로 최하위 — [openai/mle-bench](https://github.com/openai/mle-bench)
- 2025–2026 신규 벤치마크(snippet): DAComp(데이터 lifecycle 전반) [arXiv 2512.04324](https://arxiv.org/pdf/2512.04324), DARE-bench(modeling·instruction fidelity) [arXiv 2602.24288](https://arxiv.org/pdf/2602.24288), web-agent 기반 적응형 ML 벤치마크(Image/Audio 약세, tabular 상대적 양호) [arXiv 2509.09321](https://arxiv.org/pdf/2509.09321), LATTEArena(LLM tabular feature engineering 평가) [arXiv 2606.09004](https://arxiv.org/pdf/2606.09004)
- MLE-bench 지표 비판: medal은 all-or-nothing이라 percentile 점수가 더 낫다는 주장 존재 (snippet) — [MLE-World arXiv 2610.37175](https://arxiv.org/pdf/2610.37175)

### Inferences
- 벤치마크마다 지표가 다르다(success rate, medal, APS, relative performance). 논문 간 수치를 바로 비교하면 안 된다.

### Gaps
- MLAgentBench 최신 success rate, DSBench 2025–2026 최신 SOTA: 확인 못함.
- AutoML-Agent 원 논문의 정량 결과: 확인 못함.

---

## Q4. Hybrid 설계: LLM + classical AutoML (AutoGluon/FLAML), LLM 피처 엔지니어링, LLM 탐색공간 설계

### Takeaway
"LLM이 AutoGluon을 tool로 호출"하는 방식(MLZero)은 견고하지만 AutoGluon 성능이 천장이 된다. 최근 근거는 LLM을 **탐색공간/코드 모듈 제안자**로 두고 classical HPO·앙상블이 실제 탐색을 하는 쪽이 tabular에서 가장 안전한 이득을 낸다는 것이다.

### Cited Findings
- MLZero는 AutoGluon 등 AutoML backbone을 감싼 multi-agent wrapper. iML-Bench 9개 중 5개에서 0.00점이라 "wrapper ceiling"이 지적됨 — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1)
- Agentic Search Spaces (Sergazinov et al., arXiv 2609.16309, 2026-09): 모델을 preprocessing/embedding/architecture/training/inference 모듈로 나누고, 에이전트가 각 모듈의 후보 코드를 제안, classical HPO가 기본 하이퍼파라미터와 함께 탐색. 45개 데이터셋에서 평균 상대 이득 0.6%(중소형 회귀는 2.0%). 동일 튜닝·앙상블 예산에서 추가 비용 없음. TabArena에서 5개 모델 family 중 4개의 Elo 상승, 상위 2개 agentic 앙상블이 conventional-model AutoGluon 앙상블보다 우수 — [arXiv 2609.16309](https://arxiv.org/abs/2609.16309)
  - 같은 논문 스니펫: agentic RealMLP 공간 앙상블이 단일 family 중 최강이지만 multi-model AutoGluon 시스템에는 밀림 — [arXiv 2609.16309 PDF](https://arxiv.org/pdf/2609.16309) (snippet; 위 초록과 "AutoGluon"의 범위가 다름. 초록은 "conventional-model AutoGluon ensemble", 스니펫은 "multi-model AutoGluon system")
- LightAutoDS-Tab: 여러 AutoML을 tool로 묶은 agentic 시스템 (snippet) — [arXiv 2507.13413](https://arxiv.org/pdf/2507.13413)
- TabFM-Auto: tabular foundation model용 self-evolving pipeline (snippet) — [arXiv 2609.37989](https://arxiv.org/pdf/2609.37989)
- MLE-STAR는 manual description을 넣어야 RealMLP를 통합했다. 스스로 검색해서는 찾지 못함 → 도메인 지식 주입 경로가 필요 — [Google Research blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)
- CAAFE: 생성 피처에 자연어 설명을 붙이는 LLM 피처 엔지니어링. 범위는 preprocessing/FE에 한정 — [Survey arXiv 2510.04023](https://arxiv.org/pdf/2510.04023). 정량 결과는 확인 못함.

### Inferences
- 자체 AutoML 설계 시 권장 구조(추론): classical core(AutoGluon/FLAML류 HPO + stacking)를 유지하고, LLM은 (1) 데이터 프로파일링·태스크 해석, (2) 피처/모듈 후보 코드 생성, (3) 탐색공간 확장, (4) 실패 디버깅에 국한. 최종 선택·앙상블은 정량 검증으로만.
- 비정형(이미지·텍스트·멀티모달) 또는 비표준 태스크(커스텀 metric, 이상한 데이터 포맷)에서는 LLM 코드 생성 레이어의 가치가 크다. 순수 tabular에서는 이득이 작다(0.6% 수준).

### Gaps
- FLAML을 tool로 쓰는 LLM 에이전트의 정량 평가: 확인 못함.
- CAAFE 원 논문 수치(NeurIPS 2023): 이번 조사에서 확인 못함.

---

## Q5. 실패 모드와 "강한 AutoML baseline을 이기는가"에 대한 증거

### Takeaway
주요 실패는 invalid submission/런타임 에러, data leakage(테스트 통계 사용), 제공 데이터 누락, 존재하지 않는 컬럼·API hallucination, 익숙한 방법 편향, 모호한 태스크 해석, 비용이다. Tabular에서 AutoGluon 대비 우위는 일부 논문에서 근소하게 보고될 뿐 일관되지 않다. 같은 조건에서 AutoGluon이 여러 LLM 에이전트(MLZero, MLE-STAR, AutoML-Agent)를 이긴 사례도 있다.

### Cited Findings
- iML의 MLE-Bench Lite subset(20개, Gemini-2.5-Flash, P100, 5h, 3 runs) 비교 — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1):

| System | Valid | Above Median | Any Medal | APS |
|---|---|---|---|---|
| iML | 85% | 80% | 45% | 0.77 |
| AutoGluon | 80% | 55% | 40% | 0.66 |
| MLZero | 60% | 45% | 30% | 0.54 |
| MLE-STAR | 55% | 40% | 15% | 0.43 |
| AutoML-Agent | 40% | 25% | 5% | 0.22 |

  - iML-Bench APS: iML 0.58, AutoGluon 0.42, MLE-STAR 0.42, AutoML-Agent 0.36, MLZero 0.22 — 같은 출처
  - 주의: Gemini-2.5-Flash·5h 조건이라 MLE-STAR 원 논문(63.6%)과 크게 다르다. 저자 자체 시스템 평가라는 점도 감안 필요.
- 디버깅 예산 효과: K=0이면 valid 40%, medal 15%; K=10에서 최적(medal 45%). K>10은 runtime +13%에 이득 없음 — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1)
- 백본 의존: Qwen2.5-Coder-7B는 valid 15%, APS 0.14 — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1) (MLZero의 "8B로도 우수" 주장과 대조됨 — [arXiv 2505.13941](https://arxiv.org/abs/2505.13941))
- Hallucination: AutoML-Agent의 텍스트 기반 "pseudo data analysis"가 없는 컬럼이나 맞지 않는 tensor shape을 참조한 계획을 냄. 모호한 ID 매핑(MLSP 2013 Bird)에서는 모든 방법이 실패 — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1)
- Leakage: 에러 없이 돌지만 비현실적인 코드가 생성됨. 예를 들어 테스트 데이터를 자기 통계로 전처리. 데이터 소스 일부 무시, scikit-learn 같은 익숙한 방법 편향, 피처 엔지니어링을 다 보기 전에 모델 선택·튜닝으로 넘어가는 문제 — [Google Research blog](https://research.google/blog/mle-star-a-state-of-the-art-machine-learning-engineering-agents/)
- 벤치마크 자체의 leakage: MLE-bench 일부 competition에 data-prep/leakage 이슈 존재, v2로 수정 연기 — [openai/mle-bench](https://github.com/openai/mle-bench)
- Test-set feedback을 쓴 제출(Disarray 77.78%)은 별도 "not directly comparable"로 분리 → 평가 오염 위험의 실제 사례 — [openai/mle-bench](https://github.com/openai/mle-bench)
- Contamination: MLE-bench 저자들은 contamination 효과를 입증하지 못했지만 여전히 우려라고 언급, plagiarism/cheating 감지 도구 제공 — [ICLR 2025 slides](https://iclr.cc/media/iclr-2025/Slides/30860.pdf), [arXiv 2410.07095](https://arxiv.org/pdf/2410.07095)
- 재현성: v1/v2 간 헤드라인 수치가 바뀐 사례(R&D-Agent, Agent K) — [arXiv 2505.14738](https://arxiv.org/abs/2505.14738?context=cs), [arXiv 2411.03562v2](https://arxiv.org/pdf/2411.03562v2). 리더보드는 seed ≥3 + SEM을 요구하고, 상위권 SEM은 ±0.4–3.6%p — [openai/mle-bench](https://github.com/openai/mle-bench)
- 과장된 주장: Agent K의 "Grandmaster급" 주장에 대한 Kaggle GM의 공개 반박 — [Analytics India Magazine](https://analyticsindiamag.com/ai-features/kaggle-grandmaster-level-agents-are-total-unqualified-bs)
- 비용: 다중 sub-agent는 토큰 비용을 키움, 모든 호출에 최상위 모델을 쓰는 비효율 → LLM routing 제안 — [arXiv 2604.14455](https://arxiv.org/html/2604.14455)
- Overfitting to validation: AIBuildAI는 검증 metric으로 후보를 고르고 private test로 보고하지만, 정량적인 overfitting 분석은 없다 — [arXiv 2604.14455](https://arxiv.org/html/2604.14455)
- 에이전트가 AutoGluon을 이긴 사례: 한 multi-agent 논문이 45% vs AutoGluon 40% medal 보고(iML 표와 동일한 수치로 보임). AutoGluon은 tabular(Steel Plate 0.89, Paddy Disease 0.96)에서 강하고 복잡/multi-label에서 약함 (snippet) — [arXiv 2602.13937](https://arxiv.org/html/2602.13937v1)

### Inferences
- "LLM 에이전트가 강한 tabular AutoML을 일관되게 이긴다"는 근거는 약하다. 동일 예산·저가 모델 조건에서는 AutoGluon이 여러 에이전트보다 높다(iML 표). 에이전트가 이길 때도 차이는 수 %p 이하이며, 대부분 저자 자체 평가다.
- 에이전트 레이어를 넣는다면 필요한 가드레일(추론): (1) 실행 전 leakage 정적 검사(MLE-STAR 방식), (2) fit은 train fold에서만 하도록 interface contract로 강제(iML 방식), (3) hold-out을 에이전트가 볼 수 없게 격리, (4) 디버그 루프 상한(K≈10), (5) 최종 선택은 CV 기반이고 test feedback은 금지, (6) seed 반복과 분산 보고.

### Gaps
- TabArena/AMLB 같은 표준 tabular 벤치마크에서 end-to-end LLM 에이전트와 AutoGluon best_quality를 동일 시간 예산으로 비교한 독립 연구: 확인 못함 (Agentic Search Spaces는 "에이전트가 공간 설계 + HPO" 하이브리드라 end-to-end 에이전트 비교는 아님).
- 에이전트 출력에서 실제 leakage 발생률을 정량화한 연구: 확인 못함.
