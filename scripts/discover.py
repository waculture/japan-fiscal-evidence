"""データの所在を確認するための探索スクリプト。

e-Stat の統計表ID一覧や、日本銀行・内閣府の配布ファイルの場所を調べ、
discovery/ に書き出す。分析には使わない（取得先を決めるための下調べ）。
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

OUT = Path("discovery")
OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "japan-fiscal-evidence (+https://github.com/waculture/japan-fiscal-evidence)"}
LOG: list[str] = []


def log(msg: str) -> None:
    print(msg)
    LOG.append(msg)


def text_of(v) -> str:
    if isinstance(v, dict):
        return str(v.get("$", ""))
    return "" if v is None else str(v)


def estat_list(app_id: str, stats_code: str, word: str, fname: str) -> None:
    url = "https://api.e-stat.go.jp/rest/3.0/app/json/getStatsList"
    params = {"appId": app_id, "statsCode": stats_code, "searchWord": word, "limit": 1000}
    try:
        r = requests.get(url, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        js = r.json()
        root = js["GET_STATS_LIST"]
        status = root["RESULT"]["STATUS"]
        if status != 0:
            log(f"[e-Stat] {fname}: STATUS={status} {root['RESULT'].get('ERROR_MSG')}")
            return
        tables = root["DATALIST_INF"].get("TABLE_INF", [])
        if isinstance(tables, dict):
            tables = [tables]
        rows = []
        for t in tables:
            rows.append(
                {
                    "id": t.get("@id"),
                    "stat_name": text_of(t.get("STAT_NAME")),
                    "statistics_name": text_of(t.get("STATISTICS_NAME")),
                    "title": text_of(t.get("TITLE")),
                    "cycle": text_of(t.get("CYCLE")),
                    "survey_date": text_of(t.get("SURVEY_DATE")),
                    "open_date": text_of(t.get("OPEN_DATE")),
                    "updated": text_of(t.get("UPDATED_DATE")),
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{fname}.tsv", sep="\t", index=False)
        log(f"[e-Stat] {fname}: {len(df)} tables")
    except Exception as e:  # noqa: BLE001
        log(f"[e-Stat] {fname}: ERROR {type(e).__name__}: {e}")


def list_links(page: str, fname: str, pattern: str = r"\.(xlsx?|csv|pdf|zip)$") -> list[str]:
    try:
        r = requests.get(page, headers=UA, timeout=60)
        log(f"[page] {page} -> HTTP {r.status_code}")
        r.raise_for_status()
        r.encoding = r.apparent_encoding
        hrefs = re.findall(r'href="([^"]+)"', r.text)
        links = sorted({urljoin(page, h) for h in hrefs if re.search(pattern, h, re.I)})
        (OUT / f"{fname}.txt").write_text("\n".join(links) + "\n", encoding="utf-8")
        log(f"[page] {fname}: {len(links)} file links")
        return links
    except Exception as e:  # noqa: BLE001
        log(f"[page] {fname}: ERROR {type(e).__name__}: {e}")
        return []


def dump_excel(url: str, fname: str) -> None:
    try:
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        xls = pd.ExcelFile(io.BytesIO(r.content))
        parts = [f"source: {url}", f"sheets: {xls.sheet_names}", ""]
        for sh in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sh, header=None, nrows=40)
            parts.append(f"===== sheet: {sh} (first 40 rows) =====")
            parts.append(df.to_csv(sep="\t", index=False, header=False))
        (OUT / f"{fname}.txt").write_text("\n".join(parts), encoding="utf-8")
        log(f"[excel] {fname}: sheets={xls.sheet_names}")
    except Exception as e:  # noqa: BLE001
        log(f"[excel] {fname}: ERROR {type(e).__name__}: {e}")


def dump_csv(url: str, fname: str) -> None:
    try:
        r = requests.get(url, headers=UA, timeout=60)
        r.raise_for_status()
        for enc in ("cp932", "utf-8-sig", "utf-8"):
            try:
                txt = r.content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        lines = txt.splitlines()
        head = "\n".join(lines[:25])
        tail = "\n".join(lines[-3:])
        (OUT / f"{fname}.txt").write_text(
            f"source: {url}\nrows: {len(lines)}\n--- head ---\n{head}\n--- tail ---\n{tail}\n", encoding="utf-8"
        )
        log(f"[csv] {fname}: {len(lines)} lines")
    except Exception as e:  # noqa: BLE001
        log(f"[csv] {fname}: ERROR {type(e).__name__}: {e}")


def estat_meta(app_id: str, stats_data_id: str) -> None:
    url = "https://api.e-stat.go.jp/rest/3.0/app/json/getMetaInfo"
    try:
        r = requests.get(url, params={"appId": app_id, "statsDataId": stats_data_id}, headers=UA, timeout=60)
        r.raise_for_status()
        root = r.json()["GET_META_INFO"]
        if root["RESULT"]["STATUS"] != 0:
            log(f"[meta] {stats_data_id}: {root['RESULT'].get('ERROR_MSG')}")
            return
        info = root["METADATA_INF"]
        objs = info["CLASS_INF"]["CLASS_OBJ"]
        if isinstance(objs, dict):
            objs = [objs]
        parts = [f"statsDataId: {stats_data_id}", f"title: {text_of(info['TABLE_INF'].get('TITLE'))}", ""]
        for o in objs:
            cls = o.get("CLASS", [])
            if isinstance(cls, dict):
                cls = [cls]
            parts.append(f"===== {o.get('@id')} {o.get('@name')} ({len(cls)} codes) =====")
            show = cls if o.get("@id") != "time" else cls[:5] + [{"@code": "...", "@name": "..."}] + cls[-5:]
            for c in show:
                parts.append(f"{c.get('@code')}\t{c.get('@name')}\t{c.get('@level', '')}\t{c.get('@parentCode', '')}")
            parts.append("")
        (OUT / f"estat_meta_{stats_data_id}.txt").write_text("\n".join(parts), encoding="utf-8")
        log(f"[meta] {stats_data_id}: {[(o.get('@id'), o.get('@name')) for o in objs]}")
    except Exception as e:  # noqa: BLE001
        log(f"[meta] {stats_data_id}: ERROR {type(e).__name__}: {e}")


def main() -> int:
    app_id = os.environ.get("ESTAT_APP_ID", "").strip()
    log(f"ESTAT_APP_ID length={len(app_id)}")
    if not app_id:
        log("ESTAT_APP_ID is not set; e-Stat searches skipped")
    else:
        # 消費者物価指数（statsCode 00200573）
        estat_list(app_id, "00200573", "生鮮食品及びエネルギーを除く", "estat_cpi_core_core")
        estat_list(app_id, "00200573", "長期時系列", "estat_cpi_long")
        estat_list(app_id, "00200573", "時系列", "estat_cpi_timeseries")
        # 労働力調査（statsCode 00200531）
        estat_list(app_id, "00200531", "完全失業率", "estat_lfs_unemployment")
        # 消費者物価指数の表の構造（2025年基準・2020年基準）
        estat_meta(app_id, "0004052037")
        estat_meta(app_id, "0003427113")

    # 日本銀行：需給ギャップ
    boj_links = list_links("https://www.boj.or.jp/research/research_data/gap/index.htm", "boj_gap_links")
    xlsx = [u for u in boj_links if u.lower().endswith((".xlsx", ".xls"))]
    if xlsx:
        dump_excel(xlsx[0], "boj_gap_excel_preview")

    # 内閣府：GDPギャップ（月例経済報告・今週の指標）
    list_links("https://www5.cao.go.jp/keizai3/getsurei/getsurei-index.html", "cao_getsurei_links")
    list_links("https://www5.cao.go.jp/keizai3/shihyo/index.html", "cao_shihyo_links")

    # 総務省統計局：消費者物価指数の配布ファイル（APIキー不要）
    for page, name in [
        ("https://www.stat.go.jp/data/cpi/longtime/index.html", "stat_cpi_longtime_links"),
        ("https://www.stat.go.jp/data/cpi/sokuhou/tsuki/index-z.html", "stat_cpi_monthly_links"),
        ("https://www.stat.go.jp/data/cpi/1.html", "stat_cpi_top_links"),
    ]:
        links = list_links(page, name, pattern=r"\.(xlsx?|csv|zip|html?)$")
        for u in [x for x in links if x.lower().endswith(".csv")][:6]:
            dump_csv(u, "preview_" + re.sub(r"\W+", "_", u.split("/")[-1]))

    # 日本銀行：時系列統計の一括ダウンロード（資金循環など）
    for page, name in [
        ("https://www.stat-search.boj.or.jp/info/dload.html", "boj_bulk_links"),
        ("https://www.boj.or.jp/statistics/sj/index.htm", "boj_sj_links"),
    ]:
        list_links(page, name, pattern=r"\.(xlsx?|csv|zip)$")

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (OUT / "_log.txt").write_text(f"run at {stamp}\n" + "\n".join(LOG) + "\n", encoding="utf-8")
    (OUT / "_meta.json").write_text(json.dumps({"run_at": stamp}, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
