"""公式サイト・APIからデータを取得し、data/raw/ に保存する。

取得したデータには、取得元URL・取得日時・SHA-256 を data/raw/_sources.json に記録する。
ここでは値の加工は行わない（加工は scripts/build_dataset.py）。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "japan-fiscal-evidence (+https://github.com/waculture/japan-fiscal-evidence)"}
SOURCES: dict[str, dict] = {}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(name: str, url: str, path: Path, note: str = "") -> None:
    SOURCES[name] = {
        "url": url,
        "file": str(path),
        "retrieved_at": now(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "note": note,
    }
    print(f"saved {path}")


# ---------------------------------------------------------------------------
# e-Stat：消費者物価指数（2025年基準、全国、月次、1970年〜）
# ---------------------------------------------------------------------------
CPI_TABLE = "0004052037"
CPI_ITEMS = {
    "0001": "総合",
    "0161": "生鮮食品を除く総合",
    "0178": "生鮮食品及びエネルギーを除く総合",
}
CPI_TABS = {"1": "指数", "3": "前年同月比"}


def fetch_cpi(app_id: str) -> None:
    url = "https://api.e-stat.go.jp/rest/3.0/app/json/getStatsData"
    params = {
        "appId": app_id,
        "statsDataId": CPI_TABLE,
        "cdArea": "00000",
        "cdCat01": ",".join(CPI_ITEMS),
        "cdTab": ",".join(CPI_TABS),
        "limit": 100000,
    }
    rows: list[dict] = []
    start = 1
    while True:
        params["startPosition"] = start
        r = requests.get(url, params=params, headers=UA, timeout=120)
        r.raise_for_status()
        root = r.json()["GET_STATS_DATA"]
        if root["RESULT"]["STATUS"] not in (0, 1):
            raise RuntimeError(f"e-Stat error: {root['RESULT']}")
        data = root["STATISTICAL_DATA"]["DATA_INF"]["VALUE"]
        if isinstance(data, dict):
            data = [data]
        for v in data:
            rows.append(
                {
                    "time_code": v.get("@time"),
                    "tab": v.get("@tab"),
                    "cat01": v.get("@cat01"),
                    "area": v.get("@area"),
                    "value": v.get("$"),
                    "unit": v.get("@unit", ""),
                }
            )
        nxt = root["STATISTICAL_DATA"].get("RESULT_INF", {}).get("NEXT_KEY")
        if not nxt:
            break
        start = int(nxt)
    df = pd.DataFrame(rows)
    df["item_name"] = df["cat01"].map(CPI_ITEMS)
    df["tab_name"] = df["tab"].map(CPI_TABS)
    path = RAW / "estat_cpi_2025base_national_monthly.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    safe_url = f"{url}?statsDataId={CPI_TABLE}&cdArea=00000&cdCat01={params['cdCat01']}&cdTab={params['cdTab']}"
    record("cpi", safe_url, path, "総務省 消費者物価指数（2025年基準）全国・月次。appIdは記録しない")


# ---------------------------------------------------------------------------
# 日本銀行：需給ギャップ・潜在成長率
# ---------------------------------------------------------------------------
def fetch_boj_gap() -> None:
    url = "https://www.boj.or.jp/research/research_data/gap/gap.xlsx"
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    path = RAW / "boj_gap.xlsx"
    path.write_bytes(r.content)
    record("boj_gap", url, path, "日本銀行調査統計局 需給ギャップ・潜在成長率および労働需給関連指標")


# ---------------------------------------------------------------------------
# 日本銀行：資金循環統計（一括ダウンロード）
# ---------------------------------------------------------------------------
def fetch_boj_fof() -> None:
    url = "https://www.stat-search.boj.or.jp/info/fof.zip"
    r = requests.get(url, headers=UA, timeout=300)
    r.raise_for_status()
    path = RAW / "boj_fof.zip"
    path.write_bytes(r.content)
    record("boj_fof", url, path, "日本銀行 資金循環統計 一括ダウンロード（zip本体はリポジトリに含めない）")
    import zipfile

    with zipfile.ZipFile(path) as z:
        lines = [f"{i.filename}\t{i.file_size}" for i in z.infolist()]
        listing = "\n".join(lines)
        first = z.infolist()[0]
        with z.open(first) as fh:
            head = fh.read(6000).decode("cp932", errors="replace")
    (RAW / "boj_fof_listing.txt").write_text(listing + "\n\n--- head of first file ---\n" + head, encoding="utf-8")


def main() -> int:
    errors = []
    app_id = os.environ.get("ESTAT_APP_ID", "").strip()
    jobs = [("cpi", lambda: fetch_cpi(app_id)), ("boj_gap", fetch_boj_gap), ("boj_fof", fetch_boj_fof)]
    for name, job in jobs:
        try:
            job()
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {name}: {type(e).__name__}: {e}")
            errors.append(f"{name}: {type(e).__name__}: {e}")

    src_path = RAW / "_sources.json"
    old = json.loads(src_path.read_text(encoding="utf-8")) if src_path.exists() else {}
    old.update(SOURCES)
    src_path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    (RAW / "_last_run.txt").write_text(
        f"run at {now()}\n" + ("\n".join(errors) if errors else "all ok") + "\n", encoding="utf-8"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
