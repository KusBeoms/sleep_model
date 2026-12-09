"""Apple 건강 내보내기(XML)를 '오늘 아침에 오늘 밤 예측'용 CSV로 변환한다.

행의 날짜 D = 예측하는 날(오늘).
  입력 : D 아침에 이미 알 수 있는 값 (어제 하루 + 어젯밤 수면)
  정답 : D 밤(D 15:00 ~ D+1 15:00)의 잠
값을 알 수 없으면 빈칸.

정답 컬럼
  잘잠 : 총 수면 7시간 이상 AND 수면 효율 90% 이상이면 1, 아니면 0
         수면 효율 = 실제 수면 / (누운 시각 ~ 마지막 수면 기록 끝)
         실제 수면 데이터가 없는 밤은 정답을 알 수 없어 제외한다.

입력 컬럼 (단위)
  어제 걸음수 (보), 어제 운동 시간 (분), 어제 활동 칼로리 (kcal),
  어제 서 있기 시간 (분), 어제 오른 층수 (층), 어제 일광시간 (분)
                      : '어제 하루' = 그저께 누운 시각 ~ 어젯밤 누운 시각의 합계
  어젯밤 수면 시간     : 실제 수면 (시간)
  어젯밤 깬 시간       : 잠든 뒤 깨어 있던 시간 (분)
  어젯밤 깬 횟수       : 잠든 뒤 깬 횟수
  최근 7일 평균 수면    : 어젯밤 포함 직전 7일 밤의 평균 (시간)
  어젯밤 누운 시각     : 어제 0시 기준 시간. 23.5 = 23:30, 25.25 = 오늘 01:15
  오늘 주말 여부       : D가 토/일이면 1
  어제 낮 평균 심박수   : 어제 06~18시 중 깨어 있는 동안 (bpm)
  어제 마지막 운동 후 눕기까지 시간 : 시간. 어제 운동이 없으면 빈칸

워치를 어제 깨어 있는 동안 8시간 미만 찼으면 운동 시간, 활동 칼로리,
낮 평균 심박수, 일광시간, 서 있기 시간을 빈칸으로 둔다.
"""

import csv
import xml.etree.ElementTree as ET
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).parent
XML_PATH = BASE_DIR / "apple_health_export" / "내보내기.xml"
CSV_PATH = BASE_DIR / "sleep_input.csv"

NIGHT_BOUNDARY = timedelta(hours=15)    # 15시 이전에 시작한 잠은 전날 밤으로 본다
SESSION_GAP = timedelta(minutes=120)    # 이보다 짧게 떨어진 기록은 같은 잠
MIN_SESSION = timedelta(minutes=30)     # 이보다 짧은 덩어리는 버린다
NAP_MAX = timedelta(hours=3)            # 낮(10~20시)에 시작한 3시간 미만 잠은 낮잠
DAY_START_HOUR = 6                      # 누운 시각을 모를 때 하루를 나누는 시각
DAY_HR_HOURS = (6, 18)                  # '낮' 심박수 구간
HR_BIN_MINUTES = 5                      # 운동 중 촘촘한 측정에 치우치지 않도록 구간 평균
MIN_NIGHTS_FOR_AVG = 3                  # 7일 평균에 필요한 최소 밤 수
MIN_WEAR_HOURS = 8                      # 깨어 있는 동안 워치 착용 최소 시간
GOOD_SLEEP_HOURS = 7                    # 잘잠 기준: 총 수면 시간
GOOD_SLEEP_EFFICIENCY = 0.90            # 잘잠 기준: 수면 효율
KEEP_UNLABELED = False                  # True면 잘잠을 모르는 밤도 빈칸으로 남긴다

PREFIX_QUANTITY = "HKQuantityTypeIdentifier"
SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
SLEEP_PREFIX = "HKCategoryValueSleepAnalysis"
SUM_TYPES = (
    "StepCount", "AppleExerciseTime", "ActiveEnergyBurned",
    "TimeInDaylight", "AppleStandTime", "FlightsClimbed",
)
STAGES = {"AsleepCore", "AsleepDeep", "AsleepREM"}

FEATURE_COLUMNS = [
    "어제 걸음수", "어제 운동 시간", "어제 활동 칼로리", "어젯밤 수면 시간",
    "어젯밤 깬 시간", "어젯밤 깬 횟수", "최근 7일 평균 수면", "어젯밤 누운 시각",
    "오늘 주말 여부", "어제 낮 평균 심박수", "어제 일광시간",
    "어제 마지막 운동 후 눕기까지 시간", "어제 서 있기 시간", "어제 오른 층수",
]
COLUMNS = ["날짜", *FEATURE_COLUMNS, "잘잠"]


# ---------------------------------------------------------------- 읽기

def parse_time(text):
    # 내보내기 파일의 시각은 모두 같은 시간대이므로 현지 시각만 사용
    return datetime.fromisoformat(text[:19])


def device_rank(elem):
    """같은 시간에 여러 기기가 기록하면 워치 > 아이폰 > 기타 순으로 채택."""
    device = elem.get("device") or ""
    if "model:Watch" in device:
        return 0
    if "model:iPhone" in device:
        return 1
    return 2


def read_export(path):
    sums = {name: defaultdict(list) for name in SUM_TYPES}
    sleep = defaultdict(list)
    heart = []
    workout_ends = []

    context = ET.iterparse(path, events=("start", "end"))
    _, root = next(context)
    depth = 0
    for event, elem in context:
        if event == "start":
            depth += 1
            continue
        depth -= 1
        if depth:  # 최상위 항목이 끝날 때만 처리
            continue

        if elem.tag == "Record":
            kind = elem.get("type")
            name = kind.removeprefix(PREFIX_QUANTITY)
            if kind == SLEEP_TYPE:
                sleep[elem.get("sourceName")].append((
                    parse_time(elem.get("startDate")),
                    parse_time(elem.get("endDate")),
                    elem.get("value").removeprefix(SLEEP_PREFIX),
                ))
            elif name == "HeartRate":
                heart.append((parse_time(elem.get("startDate")), device_rank(elem),
                              float(elem.get("value"))))
            elif name in sums:
                sums[name][(device_rank(elem), elem.get("sourceName"))].append((
                    parse_time(elem.get("startDate")),
                    parse_time(elem.get("endDate")),
                    float(elem.get("value")),
                ))
        elif elem.tag == "Workout":
            workout_ends.append(parse_time(elem.get("endDate")))
        root.clear()

    heart.sort()
    workout_ends.sort()
    return sums, sleep, heart, workout_ends


# ---------------------------------------------------------------- 중복 제거

def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def uncovered(start, end, covered, covered_starts):
    """[start, end] 중 covered에 없는 부분."""
    i = max(bisect_right(covered_starts, start) - 1, 0)
    if start == end:
        inside = covered and covered[i][0] <= start < covered[i][1]
        return [] if inside else [(start, end)]
    parts, cursor = [], start
    while i < len(covered) and covered[i][0] < end:
        c_start, c_end = covered[i]
        if c_end > cursor:
            if c_start > cursor:
                parts.append((cursor, c_start))
            cursor = c_end
        i += 1
    if cursor < end:
        parts.append((cursor, end))
    return parts


class Series:
    """여러 출처를 우선순위대로 합친 누적형 데이터."""

    def __init__(self, groups):
        covered, pieces = [], []
        for key in sorted(groups):
            covered_starts = [c[0] for c in covered]
            for start, end, value in groups[key]:
                length = (end - start).total_seconds()
                for s, e in uncovered(start, end, covered, covered_starts):
                    share = (e - s).total_seconds() / length if length else 1.0
                    pieces.append((s, e, value * share))
            covered = union(covered + [[s, e] for s, e, _ in groups[key]])
        self.pieces = sorted(pieces)
        self.starts = [p[0] for p in self.pieces]
        self.longest = max((e - s for s, e, _ in pieces), default=timedelta())

    def total(self, begin, end):
        """[begin, end) 합계. 기록이 하나도 없으면 None."""
        lo = bisect_left(self.starts, begin - self.longest)
        hi = bisect_left(self.starts, end)
        total, found = 0.0, False
        for s, e, value in self.pieces[lo:hi]:
            if s == e:
                if s >= begin:
                    total, found = total + value, True
            elif e > begin:
                total += value * ((min(e, end) - max(s, begin)) / (e - s))
                found = True
        return total if found else None


# ---------------------------------------------------------------- 수면

def split_sessions(records):
    sessions, last_end = [], None
    for record in sorted(records):
        if last_end is None or record[0] - last_end > SESSION_GAP:
            sessions.append([])
            last_end = record[1]
        sessions[-1].append(record)
        last_end = max(last_end, record[1])
    return sessions


def summarize(session):
    start = min(r[0] for r in session)
    end = max(r[1] for r in session)
    asleep = union((s, e) for s, e, v in session if v.startswith("Asleep"))
    night = {
        "start": start,
        "end": end,
        "has_stages": any(v in STAGES for *_, v in session),
        "asleep": asleep,
        "hours": None,
        "awake_minutes": None,
        "awake_count": None,
    }
    if asleep:
        night["hours"] = sum((e - s).total_seconds() for s, e in asleep) / 3600
    if night["has_stages"]:  # 단계 기록이 있어야 '깸'을 알 수 있다
        onset, final = asleep[0][0], asleep[-1][1]
        awake = union((max(s, onset), min(e, final))
                      for s, e, v in session
                      if v == "Awake" and s < final and e > onset)
        night["awake_minutes"] = sum((e - s).total_seconds() for s, e in awake) / 60
        night["awake_count"] = len(awake)
    return night


def build_nights(sleep):
    """날짜 -> 그 날 밤의 주 수면."""
    candidates = defaultdict(list)
    for records in sleep.values():
        for session in split_sessions(records):
            night = summarize(session)
            length = night["end"] - night["start"]
            is_nap = length < NAP_MAX and 10 <= night["start"].hour < 20
            if length < MIN_SESSION or is_nap:
                continue
            candidates[(night["start"] - NIGHT_BOUNDARY).date()].append(night)
    # 수면 단계 > 수면 기록 > 침대 기록만 있는 것 순, 같으면 긴 것
    return {
        date: max(found, key=lambda n: (n["has_stages"], bool(n["asleep"]),
                                        n["end"] - n["start"]))
        for date, found in candidates.items()
    }


# ---------------------------------------------------------------- 행 만들기

def samples_between(heart, begin, end):
    return heart[bisect_left(heart, (begin,)):bisect_left(heart, (end,))]


def daytime_heart_rate(heart, begin, end, asleep):
    bins = defaultdict(list)
    for moment, rank, bpm in samples_between(heart, begin, end):
        if any(s <= moment < e for s, e in asleep):
            continue
        key = int((moment - begin).total_seconds() // (HR_BIN_MINUTES * 60))
        bins[key].append((rank, bpm))
    means = []
    for values in bins.values():
        best = min(rank for rank, _ in values)
        chosen = [bpm for rank, bpm in values if rank == best]
        means.append(sum(chosen) / len(chosen))
    return sum(means) / len(means) if means else None


def wear_hours(heart, begin, end):
    """워치 심박이 한 번이라도 기록된 시(hour)의 개수."""
    return len({(t.date(), t.hour)
                for t, rank, _ in samples_between(heart, begin, end) if rank == 0})


def sleep_label(night):
    """잘잠: 1 / 0, 실제 수면 기록이 없으면 None."""
    if night["hours"] is None:
        return None
    in_bed_hours = (night["end"] - night["start"]).total_seconds() / 3600
    return int(night["hours"] >= GOOD_SLEEP_HOURS
               and night["hours"] / in_bed_hours >= GOOD_SLEEP_EFFICIENCY)


def rounded(value, digits):
    if value is None:
        return ""
    return round(value) if digits == 0 else round(value, digits)


def feature_row(today, nights, series, heart, workout_ends, asleep_all):
    """today 아침에 이미 알 수 있는 값만으로 FEATURE_COLUMNS를 만든다."""
    yesterday = today - timedelta(days=1)
    last_night = nights.get(yesterday)  # 어제 누워 오늘 아침에 깬 잠
    night_before = nights.get(today - timedelta(days=2))
    midnight = datetime.combine(yesterday, time())  # 어제 0시
    day_start = timedelta(hours=DAY_START_HOUR)

    # 어제 하루: 그저께 누운 시각 ~ 어젯밤 누운 시각
    begin = night_before["start"] if night_before else midnight + day_start
    end = (last_night["start"] if last_night
           else midnight + timedelta(days=1) + day_start)

    totals = {name: series[name].total(begin, end) for name in SUM_TYPES}
    awake_from = night_before["end"] if night_before else begin
    worn = wear_hours(heart, awake_from, end) >= MIN_WEAR_HOURS
    if not worn:  # 워치를 안 찼으면 일부만 잡힌 값을 쓰지 않는다
        for name in ("AppleExerciseTime", "AppleStandTime",
                     "ActiveEnergyBurned", "TimeInDaylight"):
            totals[name] = None
    elif totals["ActiveEnergyBurned"] is not None:
        # 활동이 기록된 날인데 운동/서기 기록만 없으면 0
        for name in ("AppleExerciseTime", "AppleStandTime"):
            totals[name] = totals[name] or 0.0
    if totals["StepCount"] is not None:
        totals["FlightsClimbed"] = totals["FlightsClimbed"] or 0.0

    recent = [nights[d]["hours"]
              for d in (today - timedelta(days=k) for k in range(1, 8))
              if d in nights and nights[d]["hours"] is not None]
    week_average = sum(recent) / len(recent) if len(recent) >= MIN_NIGHTS_FOR_AVG else None

    day_from = midnight + timedelta(hours=DAY_HR_HOURS[0])
    day_to = min(midnight + timedelta(hours=DAY_HR_HOURS[1]), end)
    asleep_then = [(s, e) for s, e in asleep_all if e > day_from and s < day_to]
    heart_rate = (daytime_heart_rate(heart, day_from, day_to, asleep_then)
                  if worn else None)

    bed_hour = since_workout = None
    if last_night:
        bed_hour = (end - midnight).total_seconds() / 3600
        i = bisect_right(workout_ends, end) - 1
        if i >= 0 and workout_ends[i] > begin:
            since_workout = (end - workout_ends[i]).total_seconds() / 3600

    last = last_night or {}
    return [
        rounded(totals["StepCount"], 0),
        rounded(totals["AppleExerciseTime"], 1),
        rounded(totals["ActiveEnergyBurned"], 1),
        rounded(last.get("hours"), 2),
        rounded(last.get("awake_minutes"), 1),
        rounded(last.get("awake_count"), 0),
        rounded(week_average, 2),
        rounded(bed_hour, 2),
        int(today.weekday() >= 5),
        rounded(heart_rate, 1),
        rounded(totals["TimeInDaylight"], 1),
        rounded(since_workout, 2),
        rounded(totals["AppleStandTime"], 1),
        rounded(totals["FlightsClimbed"], 0),
    ]


def build_rows(series, nights, heart, workout_ends):
    # 낮 심박수에서 제외할 수면 구간
    asleep_all = union((s, e) for n in nights.values() for s, e in n["asleep"])
    rows = []
    for date in sorted(nights):
        label = sleep_label(nights[date])  # 오늘 밤의 결과
        if label is None and not KEEP_UNLABELED:
            continue
        features = feature_row(date, nights, series, heart, workout_ends, asleep_all)
        rows.append([date.isoformat(), *features, "" if label is None else label])
    return rows


def main():
    sums, sleep, heart, workout_ends = read_export(XML_PATH)
    series = {name: Series(groups) for name, groups in sums.items()}
    nights = build_nights(sleep)
    rows = build_rows(series, nights, heart, workout_ends)

    # utf-8-sig: 엑셀에서 한글이 깨지지 않도록
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)

    good = sum(row[-1] == 1 for row in rows)
    bad = sum(row[-1] == 0 for row in rows)
    print(f"{CSV_PATH.name} 저장: {len(rows):,}행, {rows[0][0]} ~ {rows[-1][0]}")
    print(f"잘잠 1: {good}, 0: {bad}, 전체 {len(nights):,}밤 중 {len(nights) - len(rows):,}밤 제외")


if __name__ == "__main__":
    main()
