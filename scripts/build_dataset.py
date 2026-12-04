"""data/raw/ のデータを分析用の四半期データに整形し、data/processed/ に保存する。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

# 消費税率引き上げ（PREREGISTRATION.md H2）：引き上げ月を含む四半期から4四半期
TAX_HIKES = {"tax1989": "1989-04", "tax1997": "1997-04", "tax2014": "2014-04", "tax2019": "2019-10"}


def load_cpi_monthly() -> pd.DataFrame:
    df = pd.read_csv(RAW / "estat_cpi_2025base_national_monthly.csv", dtype=str)
    df = df[(df["tab"] == "1") & (df["area"] == "00000")]
    # 月次コードは YYYY00MMMM（例 2026001010）。年次コード（末尾0000）は除く
    df = df[df["time_code"].str[-4:] != "0000"].copy()
    df["month"] = pd.PeriodIndex(
        df["time_code"].str[:4] + "-" + df["time_code"].str[-2:], freq="M"
    )
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    wide = df.pivot_table(index="month", columns="cat01", values="value").sort_index()
    return wide.rename(columns={"0001": "cpi_all", "0161": "cpi_core", "0178": "cpi_core_core"})


def load_boj_gap() -> pd.DataFrame:
    x = pd.read_excel(RAW / "boj_gap.xlsx", sheet_name="data1", header=None)
    x = x[x[0].astype(str).str.match(r"^\d{4}\.\dQ$")].copy()
    q = pd.PeriodIndex(x[0].str.replace(".", "Q", regex=False).str[:6], freq="Q")
    out = pd.DataFrame(
        {
            "output_gap_boj": pd.to_numeric(x[1], errors="coerce").values,
            "unemployment_boj": pd.to_numeric(x[10], errors="coerce").values,
        },
        index=q,
    )
    out.index.name = "quarter"
    return out


def main() -> None:
    cpi_m = load_cpi_monthly()
    cpi_m.to_csv(OUT / "cpi_monthly.csv", index_label="month")

    # 四半期平均（3か月すべて揃っている四半期のみ）
    grp = cpi_m.groupby(cpi_m.index.asfreq("Q"))
    cpi_q = grp.mean()[grp.count().min(axis=1) == 3]
    cpi_q.index.name = "quarter"
    yoy = (cpi_q / cpi_q.shift(4) - 1) * 100
    yoy.columns = [c.replace("cpi_", "infl_") for c in yoy.columns]

    gap = load_boj_gap()
    df = cpi_q.join(yoy).join(gap, how="left")

    for name, start in TAX_HIKES.items():
        q0 = pd.Period(start, freq="M").asfreq("Q")
        df[name] = [(1 if q0 <= q <= q0 + 3 else 0) for q in df.index]

    df.to_csv(OUT / "h2_quarterly.csv", index_label="quarter")
    print(f"saved {OUT / 'h2_quarterly.csv'}: {df.index.min()}–{df.index.max()}, {len(df)} rows")


if __name__ == "__main__":
    main()
