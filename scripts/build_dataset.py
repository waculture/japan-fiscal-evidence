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


def load_gdp_nominal() -> pd.Series:
    """内閣府 名目GDP 原系列（四半期、10億円）"""
    x = pd.read_csv(RAW / "cao_gdp_nominal_original_q.csv", header=None, encoding="cp932", dtype=str)
    labels = x[0].fillna("").str.strip()
    vals, idx, year = [], [], None
    qmap = {"1- 3.": 1, "4- 6.": 2, "7- 9.": 3, "10-12.": 4}
    for lab, v in zip(labels, x[1]):
        lab = lab.replace("\u3000", " ")
        if "/" in lab:
            y, rest = lab.split("/", 1)
            if not y.strip().isdigit():
                continue
            year, lab = int(y), rest.strip()
        lab = lab.strip()
        if year is None or lab not in qmap:
            continue
        num = pd.to_numeric(str(v).replace(",", "").strip(), errors="coerce")
        if pd.isna(num):
            continue
        idx.append(pd.Period(f"{year}Q{qmap[lab]}", freq="Q"))
        vals.append(num)
        if lab == "10-12.":
            pass
    s = pd.Series(vals, index=pd.PeriodIndex(idx, freq="Q"), name="gdp_nominal_bn")
    return s[~s.index.duplicated(keep="first")].sort_index()


def load_gov_net_lending() -> pd.Series:
    """日本銀行 資金循環統計：一般政府の資金過不足（四半期フロー、億円）"""
    v = pd.read_csv(RAW / "boj_fof_gov_netlending.csv", dtype=str)
    v = v[(v["code"] == "FOF_FFAF420L700") & (v["freq"] == "Q")]
    q = pd.PeriodIndex([f"{p[:4]}Q{int(p[4:])}" for p in v["period"]], freq="Q")
    return pd.Series(pd.to_numeric(v["value"]).values, index=q, name="gov_net_lending_100m").sort_index()


def load_import_price_q() -> pd.DataFrame:
    """日本銀行 輸入物価指数（円ベース、総平均）：四半期平均と前年同期比"""
    d = pd.read_csv(RAW / "boj_import_price_yen.csv", dtype=str)
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d.dropna(subset=["value"]).drop_duplicates("period", keep="last")
    m = pd.Series(d["value"].values, index=pd.PeriodIndex([p[:4] + "-" + p[4:] for p in d["period"]], freq="M")).sort_index()
    grp = m.groupby(m.index.asfreq("Q"))
    q = grp.mean()[grp.count() == 3]
    out = pd.DataFrame({"import_price_yen": q, "import_price_yoy": (q / q.shift(4) - 1) * 100})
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

    # 財政赤字の名目GDP比（直近4四半期の合計同士の比率。季節性を除くため）
    gdp = load_gdp_nominal()
    nl = load_gov_net_lending()
    fis = pd.concat([nl, gdp], axis=1)
    nl4 = fis["gov_net_lending_100m"].rolling(4).sum() / 10  # 億円→10億円
    gdp4 = fis["gdp_nominal_bn"].rolling(4).sum()
    fis["gov_deficit_gdp"] = -nl4 / gdp4 * 100  # 正の値＝赤字
    df = df.join(fis, how="left")
    df = df.join(load_import_price_q(), how="left")

    for name, start in TAX_HIKES.items():
        q0 = pd.Period(start, freq="M").asfreq("Q")
        df[name] = [(1 if q0 <= q <= q0 + 3 else 0) for q in df.index]

    df.to_csv(OUT / "h2_quarterly.csv", index_label="quarter")
    print(f"saved {OUT / 'h2_quarterly.csv'}: {df.index.min()}–{df.index.max()}, {len(df)} rows")


if __name__ == "__main__":
    main()
