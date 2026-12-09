"""Apple 건강 내보내기에서 수면 기록 일수를 센다."""

import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

XML_PATH = Path(__file__).parent / "apple_health_export" / "내보내기.xml"
SLEEP_TYPE = "HKCategoryTypeIdentifierSleepAnalysis"
VALUE_PREFIX = "HKCategoryValueSleepAnalysis"


def read_sleep_records(path):
    context = ET.iterparse(path, events=("start", "end"))
    _, root = next(context)
    for event, elem in context:
        if event != "end" or elem.tag != "Record":
            continue
        if elem.get("type") == SLEEP_TYPE:
            yield (
                datetime.strptime(elem.get("startDate"), "%Y-%m-%d %H:%M:%S %z"),
                datetime.strptime(elem.get("endDate"), "%Y-%m-%d %H:%M:%S %z"),
                elem.get("value").removeprefix(VALUE_PREFIX),
                elem.get("sourceName"),
            )
        root.clear()  # 메모리 절약


def night_of(start):
    """정오~다음날 정오를 하룻밤으로 보고, 잠자리에 든 날짜를 돌려준다."""
    return (start - timedelta(hours=12)).date()


def main():
    records = list(read_sleep_records(XML_PATH))
    if not records:
        print("수면 기록이 없습니다.")
        return

    asleep = [r for r in records if r[2].startswith("Asleep")]
    all_nights = {night_of(r[0]) for r in records}
    asleep_nights = {night_of(r[0]) for r in asleep}

    print(f"수면 레코드 수: {len(records):,}")
    print(f"값 종류: {dict(Counter(r[2] for r in records))}")
    print(f"기록 출처: {dict(Counter(r[3] for r in records))}")
    print()
    print(f"[밤 기준] 실제 수면(Asleep*)이 있는 밤: {len(asleep_nights):,}일")
    print(f"[밤 기준] 침대(InBed) 등 모든 수면 기록이 있는 밤: {len(all_nights):,}일")
    print(f"[참고] 시작 날짜 기준: {len({r[0].date() for r in records}):,}일")
    print(f"[참고] 종료 날짜 기준: {len({r[1].date() for r in records}):,}일")

    first, last = min(all_nights), max(all_nights)
    span = (last - first).days + 1
    print()
    print(f"기간: {first} ~ {last} (총 {span:,}일)")
    print(f"기록률: {len(all_nights) / span:.1%}")

    print()
    print("연도별 밤 수 (전체 기록 / 실제 수면)")
    total_by_year = Counter(d.year for d in all_nights)
    asleep_by_year = Counter(d.year for d in asleep_nights)
    for year in sorted(total_by_year):
        print(f"  {year}: {total_by_year[year]:>4} / {asleep_by_year[year]:>4}")


if __name__ == "__main__":
    main()
