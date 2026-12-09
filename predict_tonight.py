"""오늘 아침, 어제 활동과 어젯밤 수면을 넣으면 오늘 밤 푹 잘 확률을 알려준다.

사용법
  python predict_tonight.py          # 값을 하나씩 입력
  python predict_tonight.py --demo   # 데이터의 마지막 날 값으로 시험 실행
(먼저 python train_model.py 로 모델을 만들어 둔다.)
"""

import sys
from pathlib import Path

import pandas as pd
from joblib import load

BASE_DIR = Path(__file__).parent
HINTS = {
    "어제 걸음수": "보",
    "어젯밤 수면 시간": "시간, 예: 6.5",
    "어젯밤 깬 시간": "분",
    "어젯밤 깬 횟수": "회",
    "최근 7일 평균 수면": "시간, 예: 6.5",
    "어젯밤 누운 시각": "어제 0시 기준 시간. 23:30 -> 23.5, 오늘 01:15 -> 25.25",
    "오늘 주말 여부": "토/일이면 1, 아니면 0",
    "어제 오른 층수": "층",
}


def ask(name):
    while True:
        text = input(f"{name} ({HINTS.get(name, '')}): ").strip()
        try:
            return float(text)
        except ValueError:
            print("  숫자로 입력해 주세요.")


def main():
    saved = load(BASE_DIR / "sleep_model.joblib")
    model, features = saved["model"], saved["features"]

    if "--demo" in sys.argv:
        last = pd.read_csv(BASE_DIR / "sleep_preprocessed.csv", encoding="utf-8-sig").iloc[-1]
        values = {name: float(last[name]) for name in features}
        print(f"{last['날짜']}의 입력값으로 예측합니다.")
        for name, value in values.items():
            print(f"  {name}: {value}")
    else:
        values = {name: ask(name) for name in features}

    probability = model.predict_proba(pd.DataFrame([values], columns=features))[0, 1]
    print(f"\n오늘 밤 푹 잘 확률 {probability:.0%}")
    if "--demo" in sys.argv:
        print(f"(실제 결과: {'푹 잠' if last['잘잠'] == 1 else '못 잠'})")


if __name__ == "__main__":
    main()
