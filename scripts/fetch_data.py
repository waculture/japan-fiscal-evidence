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


def fetch_boj_fof_gov() -> None:
    """資金循環統計から一般政府の資金過不足に当たる系列を抜き出す。"""
    import re
    import zipfile

    list_url = "https://www.stat-search.boj.or.jp/info/FOFList.xlsx"
    r = requests.get(list_url, headers=UA, timeout=120)
    r.raise_for_status()
    lpath = RAW / "boj_fof_list.xlsx"
    lpath.write_bytes(r.content)
    record("boj_fof_list", list_url, lpath, "日本銀行 資金循環統計 系列コード一覧")

    sheets = pd.read_excel(lpath, sheet_name=None, header=None, dtype=str)
    hits = []
    for sh, df in sheets.items():
        for _, row in df.iterrows():
            cells = [str(c) for c in row.tolist() if isinstance(c, str)]
            joined = " | ".join(cells)
            if "一般政府" in joined and "資金過不足" in joined:
                codes = sorted({m for c in cells for m in re.findall(r"FOF_[A-Z0-9]+", c)})
                hits.append({"sheet": sh, "codes": ";".join(codes), "text": joined[:400]})
    hit_df = pd.DataFrame(hits)
    hit_df.to_csv(RAW / "boj_fof_gov_candidates.csv", index=False, encoding="utf-8")
    codes = {c for cs in hit_df.get("codes", []) for c in str(cs).split(";") if c}
    print(f"candidate codes: {len(codes)}")

    with zipfile.ZipFile(RAW / "boj_fof.zip") as z, z.open("ff_value.csv") as fh:
        vals = pd.read_csv(fh, header=None, names=["code", "freq", "period", "value"], dtype=str, encoding="cp932")
    sub = vals[vals["code"].isin(codes)]
    path = RAW / "boj_fof_gov_netlending.csv"
    sub.to_csv(path, index=False, encoding="utf-8")
    record("boj_fof_gov", "https://www.stat-search.boj.or.jp/info/fof.zip", path,
           "fof.zip（ff_value.csv）から一般政府の資金過不足に該当する系列を抽出。単位：億円")


def fetch_cao_gdp() -> None:
    """内閣府 四半期別GDP速報：名目・原系列（最新の公表）。"""
    import re
    from urllib.parse import urljoin

    top = "https://www.esri.cao.go.jp/jp/sna/sokuhou/sokuhou_top.html"
    t = requests.get(top, headers=UA, timeout=60)
    t.raise_for_status()
    t.encoding = t.apparent_encoding
    menus = [urljoin(top, h) for h in re.findall(r'href="([^"]*gdemenuja\.html)"', t.text)]
    if not menus:
        raise RuntimeError("gdemenuja.html not found on sokuhou_top")
    menu = menus[0]
    m = requests.get(menu, headers=UA, timeout=60)
    m.raise_for_status()
    csvs = [urljoin(menu, h) for h in re.findall(r'href="([^"]*gaku-mg\d+\w*\.csv)"', m.text)]
    if not csvs:
        raise RuntimeError(f"gaku-mg*.csv not found on {menu}")
    url = csvs[0]
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    path = RAW / "cao_gdp_nominal_original_q.csv"
    path.write_bytes(r.content)
    record("cao_gdp", url, path, f"内閣府 四半期別GDP速報 名目原系列（掲載ページ：{menu}）")


def fetch_boj_cgpi() -> None:
    """日本銀行 企業物価指数（接続指数、月次）と系列一覧。"""
    import re
    import zipfile

    for url, name in [
        ("https://www.stat-search.boj.or.jp/info/cgpiren_m_jp.zip", "boj_cgpiren_m.zip"),
        ("https://www.stat-search.boj.or.jp/info/PRList.xlsx", "boj_pr_list.xlsx"),
    ]:
        r = requests.get(url, headers=UA, timeout=300)
        r.raise_for_status()
        (RAW / name).write_bytes(r.content)
        record(name.split(".")[0], url, RAW / name, "日本銀行 企業物価指数")

    parts = []
    with zipfile.ZipFile(RAW / "boj_cgpiren_m.zip") as z:
        for i in z.infolist():
            parts.append(f"##### {i.filename}\t{i.file_size}")
            with z.open(i) as fh:
                parts.append(fh.read(4000).decode("cp932", errors="replace"))
    (RAW / "boj_cgpiren_listing.txt").write_text("\n".join(parts), encoding="utf-8")

    sheets = pd.read_excel(RAW / "boj_pr_list.xlsx", sheet_name=None, header=None, dtype=str)
    hits = []
    for sh, df in sheets.items():
        for _, row in df.iterrows():
            cells = [str(c) for c in row.tolist() if isinstance(c, str)]
            joined = " | ".join(cells)
            if "輸入物価" in joined and "総平均" in joined:
                hits.append({"sheet": sh, "text": joined[:500]})
    pd.DataFrame(hits).to_csv(RAW / "boj_pr_import_candidates.csv", index=False, encoding="utf-8")


IMPORT_PRICE_CODE = "PRCG20_2600000000"  # 輸入物価指数 円ベース 総平均（2020年基準）


def _extract_wide(text: str, code: str, source: str) -> list[dict]:
    import csv

    rows = list(csv.reader(io.StringIO(text)))
    header = None
    out = []
    for r in rows:
        if not r:
            continue
        if header is None and len(r) > 3 and r[3].strip().isdigit():
            header = r
            continue
        if r[0].strip() == code and header is not None:
            for per, val in zip(header[3:], r[3:]):
                if per.strip() and val.strip():
                    out.append({"source": source, "code": code, "name": r[2], "period": per.strip(), "value": val.strip()})
    return out


def fetch_boj_import_price() -> None:
    """輸入物価指数（円ベース、総平均）を、固定基準の月次データと接続指数ファイルから抜き出す。"""
    import zipfile

    out: list[dict] = []
    heads = []
    url_zip = "https://www.stat-search.boj.or.jp/info/cgpi_m_jp.zip"
    r = requests.get(url_zip, headers=UA, timeout=300)
    r.raise_for_status()
    (RAW / "boj_cgpi_m.zip").write_bytes(r.content)
    with zipfile.ZipFile(RAW / "boj_cgpi_m.zip") as z:
        for i in z.infolist():
            txt = z.read(i).decode("cp932", errors="replace")
            heads.append(f"##### {i.filename}\n" + txt[:1500])
            out += _extract_wide(txt, IMPORT_PRICE_CODE, i.filename)
    for url in [
        "https://www.stat-search.boj.or.jp/info/cgpilink1.csv",
        "https://www.stat-search.boj.or.jp/info/cgpilink2.csv",
    ]:
        rr = requests.get(url, headers=UA, timeout=120)
        rr.raise_for_status()
        txt = rr.content.decode("cp932", errors="replace")
        heads.append(f"##### {url}\n" + txt[:3000])
        out += _extract_wide(txt, IMPORT_PRICE_CODE, url.split("/")[-1])
    (RAW / "boj_cgpi_heads.txt").write_text("\n".join(heads), encoding="utf-8")
    path = RAW / "boj_import_price_yen.csv"
    pd.DataFrame(out).to_csv(path, index=False, encoding="utf-8")
    record("boj_import_price", url_zip + " / cgpilink1.csv / cgpilink2.csv", path,
           f"日本銀行 企業物価指数：輸入物価指数 円ベース 総平均（{IMPORT_PRICE_CODE}）")


def main() -> int:
    errors = []
    app_id = os.environ.get("ESTAT_APP_ID", "").strip()
    jobs = [("cpi", lambda: fetch_cpi(app_id)), ("boj_gap", fetch_boj_gap), ("boj_fof", fetch_boj_fof), ("boj_fof_gov", fetch_boj_fof_gov), ("cao_gdp", fetch_cao_gdp), ("boj_import_price", fetch_boj_import_price)]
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
