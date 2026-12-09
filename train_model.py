"""오늘 밤 푹 잘 수 있을지 예측하는 모델을 학습하고 평가한다.

입력 : sleep_input.csv (make_input_csv.py가 만든, 오늘 아침 기준 CSV)
출력 : sleep_preprocessed.csv (전처리 후 데이터), sleep_model.joblib (학습된 모델)

사전에 정한 규칙 (시험 결과를 보기 전에 정함)
  1. 값이 있는 비율이 10% 미만인 컬럼(일광시간, 마지막 운동)은 쓰지 않는다.
  2. 주 실험(A): 워치 활동 컬럼까지 빼고, 빈칸 없는 행만 쓴다. (8개 입력)
  3. 비교 실험(B): 12개 입력, 빈칸은 학습 데이터의 중앙값으로 채운다.
  4. 날짜순으로 앞 80%로 학습, 뒤 20%로 시험한다. 입력은 표준화한다.
"""

import warnings

import pandas as pd
from joblib import dump
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)  # SVC(probability) 안내문

BASE_DIR = Path(__file__).parent
RAW_CSV = BASE_DIR / "sleep_input.csv"
CLEAN_CSV = BASE_DIR / "sleep_preprocessed.csv"
MODEL_PATH = BASE_DIR / "sleep_model.joblib"

LABEL = "잘잠"
SPARSE = ["어제 일광시간", "어제 마지막 운동 후 눕기까지 시간"]
WATCH = ["어제 운동 시간", "어제 활동 칼로리", "어제 낮 평균 심박수", "어제 서 있기 시간"]
TRAIN_RATIO = 0.8


def split_by_date(df):
    cut = int(len(df) * TRAIN_RATIO)
    return df.iloc[:cut], df.iloc[cut:]


def make_models(imputer):
    """이름 -> (파이프라인, 시험할 하이퍼파라미터)"""
    def pipe(model):
        steps = ([("impute", SimpleImputer(strategy="median"))] if imputer else [])
        return Pipeline(steps + [("scale", StandardScaler()), ("model", model)])
    return {
        "로지스틱 회귀": (pipe(LogisticRegression(max_iter=1000)),
                      {"model__C": [0.01, 0.1, 1, 10]}),
        # 개선: 잘잠이 35%뿐이라 일반 모델은 거의 항상 '못 잔다'로 답한다.
        # 소수 클래스에 가중치를 줘서 '잘 잔 날'도 잡아내게 한다.
        "로지스틱(균형 가중)": (pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
                          {"model__C": [0.01, 0.1, 1, 10]}),
        "kNN": (pipe(KNeighborsClassifier()),
                {"model__n_neighbors": [5, 11, 21, 31]}),
        "SVM": (pipe(SVC(probability=True, random_state=0)),
                {"model__C": [0.1, 1, 10]}),
    }


def evaluate(name, fitted, x_test, y_test):
    proba = fitted.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "모델": name,
        "정확도": accuracy_score(y_test, pred),
        "못 잔 날 재현율": recall_score(y_test, pred, pos_label=0, zero_division=0),
        "잘 잔 날 재현율": recall_score(y_test, pred, pos_label=1, zero_division=0),
        "AUC": roc_auc_score(y_test, proba) if y_test.nunique() > 1 else float("nan"),
    }


def run(df, features, imputer, title, save=False):
    train, test = split_by_date(df)
    x_train, y_train = train[features], train[LABEL]
    x_test, y_test = test[features], test[LABEL]
    print(f"\n=== {title} ===")
    print(f"입력 {len(features)}개, 학습 {len(train)}행 ({train['날짜'].iloc[0]}~{train['날짜'].iloc[-1]}), "
          f"시험 {len(test)}행 ({test['날짜'].iloc[0]}~{test['날짜'].iloc[-1]})")
    print(f"잘잠=1 비율: 학습 {y_train.mean():.1%}, 시험 {y_test.mean():.1%}")

    rows, best = [], {}
    for name, (pipe, grid) in make_models(imputer).items():
        # 하이퍼파라미터는 학습 구간 안에서 시간순 교차검증으로만 고른다
        search = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=4), scoring="roc_auc")
        search.fit(x_train, y_train)
        best[name] = search.best_estimator_
        row = evaluate(name, search.best_estimator_, x_test, y_test)
        row["선택한 값"] = search.best_params_
        rows.append(row)

    # 기준선: 아무것도 학습하지 않은 답
    for label, value in (("항상 '잘 잔다'", 1), ("항상 '못 잔다'", 0)):
        pred = pd.Series(value, index=y_test.index)
        rows.append({
            "모델": label,
            "정확도": accuracy_score(y_test, pred),
            "못 잔 날 재현율": recall_score(y_test, pred, pos_label=0, zero_division=0),
            "잘 잔 날 재현율": recall_score(y_test, pred, pos_label=1, zero_division=0),
            "AUC": 0.5, "선택한 값": "",
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if save:
        lr = best["로지스틱 회귀"]
        coef = pd.Series(lr.named_steps["model"].coef_[0], index=features).sort_values()
        print("\n로지스틱 회귀 계수 (표준화된 입력, +면 잘 잘 확률 증가)")
        print(coef.to_string(float_format=lambda v: f"{v:+.3f}"))
        dump({"model": lr, "features": features}, MODEL_PATH)
    return table


def main():
    raw = pd.read_csv(RAW_CSV, encoding="utf-8-sig").sort_values("날짜").reset_index(drop=True)
    print(f"전처리 전: {len(raw)}행, 잘잠=1 {raw[LABEL].mean():.1%}")
    print("값이 있는 비율:\n" + raw.drop(columns=["날짜", LABEL]).notna().mean()
          .map("{:.0%}".format).to_string())

    candidates = [c for c in raw.columns if c not in ("날짜", LABEL) and c not in SPARSE]

    # 실험 A: 워치 컬럼 제외 + 빈칸 없는 행만
    a_features = [c for c in candidates if c not in WATCH]
    clean = raw[["날짜", *a_features, LABEL]].dropna().reset_index(drop=True)
    clean.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")
    print(f"\n전처리 후(A): {len(clean)}행, 잘잠=1 {clean[LABEL].mean():.1%} -> {CLEAN_CSV.name}")
    table_a = run(clean, a_features, imputer=False, title="실험 A (8개 입력, 빈칸 없는 행)", save=True)

    # 실험 B: 12개 입력 + 중앙값 채우기
    b_df = raw[["날짜", *candidates, LABEL]]
    table_b = run(b_df, candidates, imputer=True, title="실험 B (12개 입력, 중앙값 채움)")

    table_a.to_csv(BASE_DIR / "results_A.csv", index=False, encoding="utf-8-sig")
    table_b.to_csv(BASE_DIR / "results_B.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
