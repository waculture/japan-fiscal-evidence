"""H2a：需給ギャップとインフレ（PREREGISTRATION.md の H2 に従う）

推計式：infl_t = a + b * gap_{t-4} + c * infl_{t-1} + 消費税ダミー + e
物価：生鮮食品及びエネルギーを除く総合（四半期平均の前年同期比）
需給ギャップ：日本銀行調査統計局の推計値
標準誤差：Newey-West（ラグ4）

H2b（財政赤字を加えたモデル）は、資金循環統計の整形後に追加する。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib_fontja  # noqa: E402,F401  日本語フォント
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

DATA = Path("data/processed/h2_quarterly.csv")
OUT = Path("reports/h2")
OUT.mkdir(parents=True, exist_ok=True)
TAX = ["tax1989", "tax1997", "tax2014", "tax2019"]


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["quarter"] = pd.PeriodIndex(df["quarter"], freq="Q")
    return df.set_index("quarter").sort_index()


def fit(df: pd.DataFrame, infl: str, gap: str, start: str | None = None):
    d = pd.DataFrame(
        {
            "infl": df[infl],
            "gap_lag4": df[gap].shift(4),
            "infl_lag1": df[infl].shift(1),
        }
    ).join(df[TAX])
    d = d.dropna()
    if start:
        d = d[d.index >= pd.Period(start, freq="Q")]
    tax_used = [t for t in TAX if d[t].sum() > 0]
    X = sm.add_constant(d[["gap_lag4", "infl_lag1"] + tax_used])
    res = sm.OLS(d["infl"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return res, d


def verdict(res) -> str:
    b, p = res.params["gap_lag4"], res.pvalues["gap_lag4"]
    return "支持" if (b > 0 and p < 0.05) else "不支持"


def row(label: str, res, d) -> str:
    b, se, p = res.params["gap_lag4"], res.bse["gap_lag4"], res.pvalues["gap_lag4"]
    return (
        f"| {label} | {d.index.min()}–{d.index.max()} | {int(res.nobs)} | "
        f"{b:.3f} | {se:.3f} | {p:.4f} | {verdict(res)} |"
    )


def figures(df: pd.DataFrame) -> None:
    d = df[df.index >= pd.Period("1983Q1", freq="Q")]
    x = d.index.to_timestamp()

    # 図1：時系列（需給ギャップは4四半期先にずらして表示）
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.axhline(0, color="#999", lw=0.8)
    ax1.plot(x, d["infl_core_core"], color="#c0392b", lw=2, label="インフレ率（生鮮食品及びエネルギーを除く、前年同期比、左軸）")
    ax2 = ax1.twinx()
    ax2.plot(x, d["output_gap_boj"].shift(4), color="#2c6fbb", lw=2, label="需給ギャップ（4四半期前の値、右軸）")
    ax1.set_ylabel("インフレ率（%）")
    ax2.set_ylabel("需給ギャップ（%）")
    lo = min(d["infl_core_core"].min(), d["output_gap_boj"].min()) - 0.5
    hi = max(d["infl_core_core"].max(), d["output_gap_boj"].max()) + 0.5
    ax1.set_ylim(lo, hi)
    ax2.set_ylim(lo, hi)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9, frameon=False)
    ax1.set_title("需給ギャップは約1年遅れてインフレ率に表れるか", fontsize=14, loc="left")
    fig.text(0.01, 0.01, "出所：総務省「消費者物価指数（2025年基準）」、日本銀行「需給ギャップ」。作成：japan-fiscal-evidence", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig1_timeseries.png", dpi=150)
    plt.close(fig)

    # 図2：散布図（消費税ダミー期間は除いて表示）
    s = pd.DataFrame({"gap": d["output_gap_boj"].shift(4), "infl": d["infl_core_core"]}).join(d[TAX]).dropna()
    s = s[s[TAX].sum(axis=1) == 0]
    fig, ax = plt.subplots(figsize=(7, 6))
    era = pd.Series("1984–1998", index=s.index)
    era[s.index >= pd.Period("1999Q1", freq="Q")] = "1999–2021"
    era[s.index >= pd.Period("2022Q1", freq="Q")] = "2022–"
    colors = {"1984–1998": "#7f8c8d", "1999–2021": "#2c6fbb", "2022–": "#c0392b"}
    for k, c in colors.items():
        m = era == k
        ax.scatter(s.loc[m, "gap"], s.loc[m, "infl"], s=18, color=c, alpha=0.8, label=k)
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvline(0, color="#999", lw=0.8)
    ax.set_xlabel("需給ギャップ（4四半期前、%）")
    ax.set_ylabel("インフレ率（生鮮食品及びエネルギーを除く、前年同期比、%）")
    ax.set_title("需給ギャップとインフレ率", fontsize=14, loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.text(0.01, 0.01, "消費税率引き上げの影響期間は除く。出所：総務省、日本銀行", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig2_scatter.png", dpi=150)
    plt.close(fig)


def main() -> None:
    df = load()
    main_res, main_d = fit(df, "infl_core_core", "output_gap_boj")
    rob = [
        ("頑健性：生鮮食品を除く総合", *fit(df, "infl_core", "output_gap_boj")),
        ("頑健性：1999年以降", *fit(df, "infl_core_core", "output_gap_boj", start="1999Q1")),
    ]

    lines = [
        "# H2a 結果：需給ギャップとインフレ",
        "",
        f"自動生成：{datetime.now(timezone.utc).isoformat(timespec='seconds')}（`analysis/h2_output_gap_inflation.py`）",
        "",
        "判定基準は [`PREREGISTRATION.md`](../../PREREGISTRATION.md) の H2a に従います：需給ギャップ（4四半期前）の係数が正で、5%水準で有意なら「支持」。",
        "",
        "| モデル | 期間 | 観測数 | 需給ギャップ係数 | 標準誤差 | p値 | 判定 |",
        "|---|---|---|---|---|---|---|",
        row("**本推計**：生鮮食品及びエネルギーを除く総合", main_res, main_d),
    ]
    for label, res, d in rob:
        lines.append(row(label, res, d))
    lines += [
        "",
        f"**H2a の判定（本推計）：{verdict(main_res)}**",
        "",
        "頑健性の確認は判定には使いません。内閣府の需給ギャップを使った確認は、データ取得の整備後に追加します。",
        "",
        "## 本推計の詳細",
        "",
        "```",
        str(main_res.summary()),
        "```",
        "",
        "## 図",
        "",
        "![時系列](fig1_timeseries.png)",
        "",
        "![散布図](fig2_scatter.png)",
        "",
        "## 注意",
        "",
        "- 需給ギャップは日本銀行の推計値で、推計方法によって幅があります。",
        "- 係数は「需給ギャップが1%ポイント拡大すると、1年後のインフレ率が（前期のインフレ率を一定として）何%ポイント上がるか」を表します。インフレ率の前期値を含むため、長期的な効果はこれより大きくなります。",
        "- H2b（財政赤字を加えたモデル）は、資金循環統計の整形後に追加します。",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figures(df)
    print((OUT / "results.md").read_text(encoding="utf-8")[:1500])


if __name__ == "__main__":
    main()
