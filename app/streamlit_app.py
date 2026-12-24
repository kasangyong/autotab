"""autotab web UI. Run: streamlit run app/streamlit_app.py"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from autotab import Predictor
from autotab.metrics import METRICS, get_metric
from autotab.store import TrialRecord
from autotab.task import infer_problem_type

st.set_page_config(page_title="autotab", layout="wide")
st.title("autotab — 정형 데이터 AutoML")

if "predictor" not in st.session_state:
    st.session_state.predictor = None

with st.sidebar:
    st.header("1. 학습 데이터")
    train_file = st.file_uploader("CSV 업로드", type=["csv"], key="train")
    st.divider()
    st.header("저장된 모델 불러오기")
    st.caption("⚠️ 모델 파일은 pickle 형식이라 열 때 코드가 실행될 수 있습니다. 직접 만든 파일만 불러오세요.")
    model_file = st.file_uploader("predictor.joblib", type=["joblib"], key="model")
    if model_file is not None and st.button("모델 불러오기"):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "predictor.joblib").write_bytes(model_file.getvalue())
            st.session_state.predictor = Predictor.load(d)
        st.success("불러왔습니다")

if train_file is not None:
    df = pd.read_csv(train_file)
    st.subheader("데이터 미리보기")
    st.caption(f"{len(df):,} 행 × {df.shape[1]} 열")
    st.dataframe(df.head(20), use_container_width=True)

    st.header("2. 학습 설정")
    c1, c2, c3 = st.columns(3)
    label = c1.selectbox("타깃 컬럼", df.columns, index=len(df.columns) - 1)
    try:
        detected = infer_problem_type(df[label])
    except ValueError as e:
        st.error(str(e))
        st.stop()
    problem_types = ["binary", "multiclass", "regression"]
    problem_type = c2.selectbox("문제 유형", problem_types, index=problem_types.index(detected))
    metric_options = ["(기본값)"] + [m for m, v in METRICS.items() if problem_type in v.problem_types]
    metric = c3.selectbox("평가 지표", metric_options)

    c4, c5, c6 = st.columns(3)
    time_limit = c4.number_input("시간 제한 (초)", min_value=10, max_value=36_000, value=120, step=10)
    group_col = c5.selectbox("그룹 컬럼 (선택)", ["(없음)"] + [c for c in df.columns if c != label])
    folds = c6.number_input("fold 수 (0 = 자동)", min_value=0, max_value=20, value=0)

    c7, c8, c9 = st.columns(3)
    hpo = c7.checkbox("포트폴리오 후 HPO", value=True)
    stacking = c8.checkbox("L2 stacking", value=False)
    refit_full = c9.checkbox("refit_full (추론 가속)", value=False)

    if st.button("학습 시작", type="primary"):
        progress = st.empty()
        rows: list[dict] = []

        metric_obj = get_metric(None if metric == "(기본값)" else metric, problem_type)

        def on_trial(record: TrialRecord) -> None:
            rows.append(
                {
                    "model": record.name,
                    "status": record.status,
                    f"val_{metric_obj.name}": None if record.score is None else metric_obj.display(record.score),
                    "fit_time_s": round(record.fit_time, 2),
                    "note": record.error or "",
                }
            )
            progress.dataframe(pd.DataFrame(rows), use_container_width=True)

        predictor = Predictor(
            label, problem_type=problem_type, eval_metric=None if metric == "(기본값)" else metric, verbosity=0
        )
        with st.spinner("학습 중..."):
            predictor.fit(
                df,
                time_limit=float(time_limit),
                num_folds=int(folds) or None,
                groups=None if group_col == "(없음)" else group_col,
                hpo=hpo,
                stacking=stacking,
                refit_full=refit_full,
                callback=on_trial,
            )
        st.session_state.predictor = predictor
        st.success(f"완료: {predictor.fit_summary['fit_seconds']}초")

predictor: Predictor | None = st.session_state.predictor
if predictor is not None:
    st.header("3. 결과")
    s = predictor.fit_summary
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("검증 점수 (" + s["metric"] + ")", f"{s['ensemble_val_score']:.4f}")
    m2.metric("학습한 모델 수", s["models_trained"])
    m3.metric("검증 방식", s["validation"])
    m4.metric("소요 시간", f"{s['fit_seconds']}s")

    tab_board, tab_weights, tab_features, tab_trials = st.tabs(["리더보드", "앙상블 가중치", "피처 처리", "전체 시도"])
    with tab_board:
        st.dataframe(predictor.leaderboard(), use_container_width=True)
    with tab_weights:
        weights = pd.Series(s["ensemble_weights"], name="weight").sort_values(ascending=False)
        st.bar_chart(weights)
    with tab_features:
        st.dataframe(predictor.feature_summary(), use_container_width=True)
    with tab_trials:
        st.dataframe(predictor.trials(), use_container_width=True)

    st.header("4. 예측")
    test_file = st.file_uploader("예측할 CSV", type=["csv"], key="test")
    if test_file is not None:
        test_df = pd.read_csv(test_file)
        out = test_df.copy()
        out[f"pred_{predictor.label}"] = predictor.predict(test_df).to_numpy()
        if predictor.task is not None and predictor.task.is_classification:
            proba = predictor.predict_proba(test_df)
            for c in proba.columns:
                out[f"proba_{c}"] = proba[c].to_numpy()
        if predictor.label in test_df.columns:
            st.metric(f"이 데이터의 {s['metric']}", f"{predictor.evaluate(test_df):.4f}")
        st.dataframe(out.head(50), use_container_width=True)
        st.download_button("예측 결과 CSV 다운로드", out.to_csv(index=False).encode("utf-8"), "predictions.csv")

    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as d:
        predictor.save(d)
        buf.write((Path(d) / "predictor.joblib").read_bytes())
    st.download_button("모델 다운로드 (predictor.joblib)", buf.getvalue(), "predictor.joblib")
