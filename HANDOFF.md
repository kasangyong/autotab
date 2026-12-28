# 인수인계: autotab 검증 이어가기

작성: 2026-12-24 · 갱신: 2026-12-28 · 저장소: https://github.com/kasangyong/autotab

이 문서는 다른 컴퓨터에서 벤치마크 검증을 이어갈 사람(또는 에이전트)을 위한 것이다. 엔진 설명은 [README.md](README.md)와 [docs/design/automl-engine-arch.md](docs/design/automl-engine-arch.md), 지금까지의 검증 결과는 [reports/autotab 검증과 개선 결과.md](reports/autotab%20검증과%20개선%20결과.md)에 있다.

> **2026-12-28: 남아 있던 벤치마크를 데스크톱에서 모두 끝냈다.** 결과는 보고서 5.1절, 6.1절, 7.1절에 있다. 아래 2절은 다시 돌린 배경, 3~6절은 재현 방법으로 남겨 둔다. 다음 작업은 보고서 9절을 본다.

## 1. 지금 상태

| 항목 | 상태 |
|---|---|
| 엔진(라이브러리, CLI, Streamlit UI) | 완료. 테스트 70개, ruff, mypy 통과 |
| 개발용 20개 데이터셋 비교, ablation, 1차 메타 포트폴리오 | 완료. 보고서 1~6절 |
| 홀드아웃 40개 비교(동결 엔진) | 완료. 보고서 7절. AutoGluon medium 대비 35승 5패, 오류비 중앙값 0.923 |
| v3 엔진(forest 첫 묶음 수정) 홀드아웃 검증 | 완료(데스크톱). AutoGluon medium 대비 28승 12패, 오류비 중앙값 0.981. 보고서 7.1절 |
| 데이터셋 60개로 메타 포트폴리오 재시도 | 완료(데스크톱). 기본 포트폴리오보다 낫지 않아(24승 36패) 기본값 유지. 보고서 6.1절 |
| README에 홀드아웃 결과 반영 | 완료 |
| 이번 단계 독립 평가(위험/보통/통과) | 완료. 1차 보통, 지적 사항을 고친 뒤 통과 |

저장소에는 결과 요약표(`benchmarks/results/summary/`)만 있다. 데이터(`benchmarks/data/`)와 실행별 원자료(`benchmarks/results/runs/`, `zoo/`, `portfolios/`)는 용량 때문에 올리지 않았다. 새 컴퓨터에서는 처음부터 다시 만든다.

## 2. 왜 다시 돌려야 하나

12월 23일 밤 노트북(Windows, 4코어, 8GB)에서 다음 일이 겹쳤다.

- 다른 세션의 영상 렌더링(headless Chrome, ffmpeg)이 23:00~07:00경 최대 4코어 사용
- 다른 프로젝트의 Streamlit 대시보드가 1코어를 계속 사용
- 07:11~08:40 노트북 절전

그 결과 v3 실행은 동결 실행보다 Linear 학습 시간이 중앙값 1.4배 길었다(120회 중 41회는 2배 넘게). wall-robot-navigation에서는 모든 모델이 덜 학습돼 오류가 14배가 됐다. 60초 예산 벤치마크는 기계 속도가 곧 점수라서, 같은 기계에서 다른 일을 하면 결과를 쓸 수 없다.

**컴퓨터를 바꾸면 노트북 결과와 섞을 수 없다.** autotab, AutoGluon, FLAML, LightGBM 기준선을 모두 새 컴퓨터에서 다시 돌려야 한다.

## 3. 환경 준비

Python 3.11 기준. venv 3개를 분리한다. AutoGluon과 FLAML은 pandas 버전 요구가 autotab과 달라서 같은 venv에 넣지 않는다.

```bash
git clone https://github.com/kasangyong/autotab
cd autotab

# 1) autotab (프로젝트 venv)
python -m venv .venv
.venv/bin/pip install -e ".[dev,bench,ui]"   # Windows는 .venv/Scripts/

# 2) AutoGluon (노트북에서는 1.6.4)
python -m venv ~/venvs/ag
~/venvs/ag/bin/pip install autogluon "fastdownload==0.0.7" "plum-dispatch==2.10.1"   # 두 버전을 고정해야 fastai 신경망이 학습됨(Windows에서 확인)

# 3) FLAML (노트북에서는 2.8.0)
python -m venv ~/venvs/flaml
~/venvs/flaml/bin/pip install "flaml[automl]"
```

설치 후 `.venv/bin/python -m pytest -q`로 테스트 70개가 통과하는지 먼저 확인한다(4코어 노트북에서 약 6분).

venv와 데이터는 OneDrive, Dropbox 같은 동기화 폴더 밖에 둔다. 노트북에서는 OneDrive 안에 둬서 설치가 매우 느렸다.

## 4. 실행 순서

모든 명령은 `benchmarks/` 폴더에서 실행한다. **벤치마크는 한 번에 하나만 돌린다.** 둘을 동시에 돌리거나 테스트를 같이 돌리면 서로 CPU를 뺏어 결과가 오염된다. 이 문제는 노트북에서 실제로 두 번 있었다.

```bash
cd benchmarks
PY=../.venv/bin/python
AG=~/venvs/ag/bin/python
FL=~/venvs/flaml/bin/python

# 1. 데이터 60개 다운로드와 분할 (dev 20 + holdout 40, seed 0,1,2)
$PY prepare.py

# 2. 기준선과 비교 대상 (각 180회 × 약 65초 ≈ 3.3시간, LightGBM은 몇 분)
$PY run_autotab.py --system lgbm_default
$PY run_autotab.py --system autotab
$AG run_autogluon.py --preset medium_quality --system autogluon_medium
$FL run_flaml.py

# 3. 메타 포트폴리오: zoo 평가 → LODO 포트폴리오 → 실행
$PY zoo.py --workers 4 --cap 30       # 노트북 4코어에서 3,000건에 약 8시간
$PY build_portfolio.py
$PY run_autotab.py --system autotab_meta

# 4. 채점
# --name을 바꿔서 저장소에 있는 기존 요약(접미사 없음 = 노트북, _pc = 데스크톱)을 덮어쓰지 않는다
$PY score.py --systems autotab,autogluon_medium,flaml,lgbm_default --reference autotab --group holdout --name main_holdout_NEW
$PY score.py --systems autotab,autogluon_medium,flaml,lgbm_default --reference autotab --group dev --name main_dev_NEW
$PY score.py --systems autotab,autogluon_medium,flaml,lgbm_default --reference autotab --group all --name main_all_NEW
$PY score.py --systems autotab,autogluon_medium,flaml,lgbm_default --reference autotab --group holdout --exclude brazilian-houses --name main_holdout_NEW_no_brazilian
$PY score.py --systems autotab_meta,autotab --reference autotab_meta --group all --name meta_portfolio_NEW
$PY ablation.py --name ablation_NEW
```

메모:
- 모든 러너는 중단 후 다시 실행하면 이미 끝난 실행(`info.json`이 있는 것)을 건너뛴다.
- 60초 예산은 벽시계 기준이라 코어가 많아도 실행 하나의 시간은 같다. 코어 수는 각 실행 안에서 학습되는 모델 수를 늘린다.
- zoo의 `--workers`는 코어 수에 맞춰 늘려도 된다. 단 `--cap 30`은 그대로 둔다(60초 실행 안에서 모델 하나가 받는 시간에 맞춘 값).
- Linux에서는 AutoGluon `best_quality`를 기본 설정으로 다시 시도해 볼 만하다. 노트북(Windows)에서는 Ray 병렬 fold와 DyStack이 실패해 `--no-dystack --sequential`로만 돌았다.

## 5. 오염 점검

`common.run_all`이 실행마다 `info.json`에 `foreign_cpu`를 기록한다. 실행하는 동안 **다른 프로세스**가 쓴 CPU 비율이다(0~1). 지금 구현은 Windows API(`GetSystemTimes`)를 쓰기 때문에 **Linux에서는 NaN이 기록된다.** Linux로 옮기면 `benchmarks/common.py`의 `_system_busy_seconds()`를 `/proc/stat` 기반으로 바꿔야 한다(user+nice+system+irq+softirq+steal 합계를 USER_HZ로 나눔). 자기 프로세스의 CPU를 재는 `_own_cpu_seconds()`도 Linux에서는 자식 프로세스를 전혀 세지 않으므로 같이 바꾼다. 그대로 두면 AutoGluon처럼 자식 프로세스를 쓰는 실행이 오염으로 잘못 잡힌다.

채점 전에 아래로 오염된 실행을 찾아 지우고 다시 돌린다.

```bash
$PY - <<'EOF'
import json, glob, os, shutil
for f in glob.glob("results/runs/*/*/seed*/info.json"):
    j = json.load(open(f))
    # LightGBM 기준선은 1초 안팎에 끝나고 시간 예산이 없어 이 기준에서 뺀다
    if j["system"] != "lgbm_default" and j.get("foreign_cpu", 0) > 0.10:
        print("contaminated:", f, j["foreign_cpu"])
        # shutil.rmtree(os.path.dirname(f))   # 확인 후 주석 해제
EOF
```

시간 초과도 같이 본다. 60초 예산에 75초를 넘긴 실행은 원인을 확인한다. 절전이 원인이면 해당 실행을 지우고 다시 돌린다. 시스템 자체의 시간 초과라면 그대로 두고 보고서에 적는다.

## 6. 해석할 때 주의할 점

- **홀드아웃은 v3 엔진에는 완전히 깨끗하지 않다.** forest 수정은 홀드아웃의 online-news에서 시간 초과(110초)를 보고 만든 것이다. 정확도를 바꾸는 수정은 아니지만, 보고서에는 이 사실을 적는다. 새 컴퓨터에서 `autotab`으로 돌리는 엔진이 바로 이 v3다.
- **brazilian-houses는 따로 본다.** 타깃이 다른 컬럼의 합이라, 선형 모델이 있는 autotab이 거의 0 오류를 낸다. 기하평균 오류비를 크게 끌어내리므로 이 데이터셋을 뺀 수치와 중앙값을 같이 보고한다.
- **AutoGluon의 fastai는 노트북에서 빠졌고 데스크톱에서는 포함됐다.** `import fastai`가 돼도 학습에서 실패할 수 있다. 로그에 `NeuralNetFastAI to fail`이 없는지 확인한다.
- **메타 포트폴리오 1차 결과는 실패였다**(20개, 9승 11패). 이번 재시도는 데이터셋 수만 늘리고 greedy 방식(순위 기반)은 그대로 둔다. 두 가지를 같이 바꾸면 무엇이 효과를 냈는지 가릴 수 없다. 그래도 낫지 않으면 다음 후보는 OOF 예측을 저장하는 앙상블 기준 greedy(TabRepo식)다. 이걸 하려면 `zoo.py`가 OOF를 저장하도록 고쳐야 한다.

## 7. 끝난 뒤 할 일

1. 보고서 7절에 v3 결과를 덧붙이고, 6절에 60개 메타 포트폴리오 결과를 추가한다. 새 컴퓨터 결과라면 실험 설정(1절)의 하드웨어를 갱신한다.
2. README의 벤치마크 표를 갱신한다(dev / holdout 따로).
3. 메타 포트폴리오가 기본 포트폴리오보다 확실히 나으면(홀드아웃에서 유의) `src/autotab/portfolio.py`의 기본값 교체를 검토한다. 아니면 그대로 둔다.
4. 독립 평가를 받는다(위험/보통/통과). 통과해야 마무리.
5. 커밋하고 푸시한다. 커밋 메시지와 PR 본문에는 AI 도구 관련 표기를 넣지 않는다.

그 다음 단계로 정해 둔 것: 5분 예산 재측정, 시계열 확장(`Task`와 `make_splits`가 확장 지점).
