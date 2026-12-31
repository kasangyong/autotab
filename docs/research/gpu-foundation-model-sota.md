# GPU 파운데이션 모델 후보 조사

조사일: 2026-12-31. 목적: autotab의 후보 모델로 표 데이터 파운데이션 모델을 추가해 RTX 2070 SUPER(8GB)를 활용한다.

## 후보

| | TabICLv2 | Mitra-v2 | TabDPT-Turbo |
|---|---|---|---|
| 발행일 | 2026-02 (`tabicl` 2.2.1: 2026-12-04) | 2026-09-03 | 2026-06 |
| TabArena Elo(전체 51개) | 1,568.5 | 1,774.6 | 이번 조사에서 확인 못함 |
| 상업 이용 | 가능 (코드 BSD-3, AutoGluon 문서에 상업 이용 무료로 표기) | 가능 (가중치·코드 Apache-2.0) | 가능 (Apache-2.0) |
| 분류 / 회귀 | 둘 다 | 둘 다 | 둘 다 |
| 한도 | 50만 행, 2,000열, 클래스 제한 없음 | 문맥 최대 16,384~32,768행, 256열로 축소, 10클래스 초과는 계층 분해 | 10만 행, 160클래스 |
| 60초 예산 적합성 | 높음. 데이터마다 학습하지 않음 | 낮음. 위 점수는 폴드당 250초 미세조정 포함 | 측정 필요 |
| 8GB GPU | 공식 수치 없음, 측정 필요. CPU/디스크 오프로드 지원 | 공식 수치 없음, 측정 필요 | 공식 수치 없음 |
| 설치 | `pip install tabicl` | AutoGluon 1.6 이상, `tabarena` 등 | AutoGluon 경유 |
| 현재 코드와의 거리 | 가까움. `models/fm.py`에 분류용 래퍼가 있음(실제 가중치로는 미검증) | 새 래퍼 필요 | 새 래퍼 필요 |

Elo는 모두 [Mitra-v2 보고서](https://arxiv.org/html/2609.04540)(개발사 자체 평가, 1시간 조건)의 값을 요약본으로 읽은 것이다. 독립 재현은 찾지 못했다.

## 제외한 모델

이들보다 새롭거나 점수가 높은 모델도 있지만, 가중치가 비상업용이거나 상업 라이선스를 따로 사야 한다.

- TabFM (2026-07, Elo 1,773.5)
- EXAONE Tabular (2026-08, 모델 카드 기준 Elo 1,755)
- TabPFN-3 (2026-05, Elo 1,637.5), TabPFN-3.5 (2026-09)

## 추월 여부

TabICLv2는 Mitra-v2, TabFM, TabPFN-3에 추월당했다. 상업 이용이 가능한 모델 중에서는 Mitra-v2가 점수상 앞선다. 다만 그 점수는 미세조정을 포함하므로 60초 예산에서도 같은 순위라는 근거는 없다.

## 추천: TabICLv2

- 데이터마다 학습할 필요가 없어 60초와 5분 예산에 맞는다.
- 이미 있는 래퍼를 회귀까지 넓히면 되어 변경이 작다.
- 5분 예산에서 부족하면 그다음에 Mitra-v2를 검토한다.

## 우리 데이터로 비교할 계획

1. 8GB GPU에서 행 수별 메모리와 시간을 재고 `max_rows`를 정한다.
2. 개발용 20개 데이터셋, 시드 3개로 `autotab`과 `autotab + 파운데이션 모델`을 같은 예산에서 비교한다.
3. 설정을 고정한 뒤 처음 보는 40개에서 한 번만 평가한다.
4. 채택 기준: 홀드아웃에서 승리가 패배보다 많고, 오류비 중앙값이 1보다 작고, 로그 오류비 Wilcoxon p < 0.05.

주의:
- AutoGluon 문서는 TabICLv2와 TabDPT-Turbo를 TabArena에서 메타학습한 모델로 표시한다. 우리 60개 데이터셋과 겹치면 점수가 부풀 수 있으므로, 겹치는 데이터셋을 뺀 결과도 함께 낸다.
- GPU를 쓰는 결과는 CPU만 쓰는 AutoGluon 결과와 공정한 비교가 아니므로 표를 나눈다.

## 출처

- [Mitra-v2 기술 보고서](https://arxiv.org/html/2609.04540) (2026-09-03)
- [TabICLv2 논문](https://arxiv.org/abs/2602.11139) (2026-02), [PyPI](https://pypi.org/project/tabicl/) (2026-12-04), [README](https://github.com/soda-inria/tabicl) (날짜 없음)
- [AutoGluon 파운데이션 모델 문서](https://auto.gluon.ai/dev/tutorials/tabular/tabular-foundational-models.html) (실행 기록 2026-12-27)
- [TabFM 논문](https://arxiv.org/pdf/2609.37959) (2026-09)
- [EXAONE Tabular 모델 카드](https://huggingface.co/LG-AI-Research/EXAONE-Tabular) (2026-08, 검색 결과로만 확인)
