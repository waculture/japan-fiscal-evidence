"""H5：2022年以降のインフレは、需要過剰よりも供給ショック（輸入物価・円安）によるものか

PREREGISTRATION.md の H5 に従う。
H5a：H2a本推計の式を2021年第4四半期までで推計し、2022年以降を動的予測。
      上昇幅（2022Q1–2024Q4平均 − 2021年平均）のうち、予測で説明できる割合が50%未満なら「支持」。
H5b：H2a本推計の式（全期間）に輸入物価（円ベース）の前年同期比（2四半期前）を加え、
      係数が正で5%水準で有意なら「支持」。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib_fontja  # noqa: E402,F401
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

DATA = Path("data/processed/h2_quarterly.csv")
OUT = Path("reports/h5")
OUT.mkdir(parents=True, exist_ok=True)
TAX = ["tax1989", "tax1997", "tax2014", "tax2019"]
EST_END = pd.Period("2021Q4", freq="Q")
BASE = (pd.Period("2021Q1", freq="Q"), pd.Period("2021Q4", freq="Q"))
SHOCK = (pd.Period("2022Q1", freq="Q"), pd.Period("2024Q4", freq="Q"))


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["quarter"] = pd.PeriodIndex(df["quarter"], freq="Q")
    return df.set_index("quarter").sort_index()


def design(df: pd.DataFrame, infl: str, imports: bool) -> pd.DataFrame:
    d = pd.DataFrame(
        {
            "infl": df[infl],
            "gap_lag4": df["output_gap_boj"].shift(4),
            "infl_lag1": df[infl].shift(1),
        }
    ).join(df[TAX])
    if imports:
        d["imp_lag2"] = df["import_price_yoy"].shift(2)
    return d


def fit(d: pd.DataFrame, end: pd.Period | None = None):
    e = d.dropna()
    if end is not None:
        e = e[e.index <= end]
    tax_used = [t for t in TAX if e[t].sum() > 0]
    xs = ["gap_lag4", "infl_lag1"] + (["imp_lag2"] if "imp_lag2" in e else []) + tax_used
    res = sm.OLS(e["infl"], sm.add_constant(e[xs])).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return res, e


def dynamic_forecast(d: pd.DataFrame, res, start: pd.Period) -> pd.Series:
    """start 以降を、インフレ率の前期値に予測値を使って順に予測する。"""
    params = res.params
    prev = d.loc[start - 1, "infl"]
    out = {}
    q = start
    while q in d.index:
        row = d.loc[q]
        needed = [c for c in params.index if c not in ("const", "infl_lag1")]
        if any(pd.isna(row[c]) for c in needed):
            break
        y = params["const"] + params["infl_lag1"] * prev
        for c in needed:
            y += params[c] * row[c]
        out[q] = y
        prev = y
        q += 1
    return pd.Series(out)


def rise(series: pd.Series, actual: pd.Series) -> float:
    base = actual.loc[BASE[0]:BASE[1]].mean()
    return series.loc[SHOCK[0]:SHOCK[1]].mean() - base


def h5a(df: pd.DataFrame, infl: str, imports: bool = False) -> dict:
    d = design(df, infl, imports)
    res, e = fit(d, end=EST_END)
    fc = dynamic_forecast(d, res, EST_END + 1)
    actual = d["infl"]
    r_act = rise(actual, actual)
    r_fc = rise(fc, actual)
    return {"res": res, "sample": e, "forecast": fc, "rise_actual": r_act, "rise_fc": r_fc, "share": r_fc / r_act}


def main() -> None:
    df = load()

    a_main = h5a(df, "infl_core_core")
    a_imp = h5a(df, "infl_core_core", imports=True)
    a_core = h5a(df, "infl_core")
    verdict_a = "支持" if a_main["share"] < 0.5 else "不支持"

    b_res, b_e = fit(design(df, "infl_core_core", imports=True))
    b_core, b_core_e = fit(design(df, "infl_core", imports=True))
    bc, bp = b_res.params["imp_lag2"], b_res.pvalues["imp_lag2"]
    verdict_b = "支持" if (bc > 0 and bp < 0.05) else "不支持"

    def arow(label, r):
        return (
            f"| {label} | {r['sample'].index.min()}–{r['sample'].index.max()} | "
            f"{r['rise_actual']:.2f} | {r['rise_fc']:.2f} | {r['share'] * 100:.0f}% |"
        )

    def brow(label, res, e):
        c, se, p = res.params["imp_lag2"], res.bse["imp_lag2"], res.pvalues["imp_lag2"]
        g, gp = res.params["gap_lag4"], res.pvalues["gap_lag4"]
        v = "支持" if (c > 0 and p < 0.05) else "不支持"
        return f"| {label} | {e.index.min()}–{e.index.max()} | {int(res.nobs)} | {c:.4f} | {se:.4f} | {p:.4f} | {g:.3f}（p={gp:.3f}） | {v} |"

    fc = pd.DataFrame(
        {
            "実績": df["infl_core_core"],
            "需給ギャップのみのモデル": a_main["forecast"],
            "輸入物価を加えたモデル": a_imp["forecast"],
        }
    ).loc["2021Q1":]

    lines = [
        "# H5 結果：2022年以降のインフレは需要過剰か、供給ショックか",
        "",
        f"自動生成：{datetime.now(timezone.utc).isoformat(timespec='seconds')}（`analysis/h5_supply_shock.py`）",
        "",
        "判定基準は [`PREREGISTRATION.md`](../../PREREGISTRATION.md) の H5 に従います。",
        "",
        "## H5a：需給ギャップで説明できる割合",
        "",
        "H2aと同じ式を2021年第4四半期までのデータで推計し、2022年以降を、実際の需給ギャップを使って予測しました（インフレ率の前期値にも予測値を使う動的予測）。",
        "上昇幅は「2022年第1四半期〜2024年第4四半期の平均」−「2021年の平均」です。",
        "",
        "| モデル | 推計期間 | 実績の上昇幅（%pt） | 予測の上昇幅（%pt） | 説明割合 |",
        "|---|---|---|---|---|",
        arow("**本推計**：需給ギャップのみ（生鮮食品及びエネルギーを除く総合）", a_main),
        arow("補足：輸入物価を加えたモデル", a_imp),
        arow("補足：需給ギャップのみ（生鮮食品を除く総合）", a_core),
        "",
        f"**H5a の判定（本推計）：{verdict_a}**（説明割合 {a_main['share'] * 100:.0f}%、基準は50%未満で支持）",
        "",
        "## H5b：輸入物価がインフレ率に波及しているか",
        "",
        "| モデル | 期間 | 観測数 | 輸入物価係数 | 標準誤差 | p値 | 需給ギャップ係数 | 判定 |",
        "|---|---|---|---|---|---|---|---|",
        brow("**本推計**：生鮮食品及びエネルギーを除く総合", b_res, b_e),
        brow("補足：生鮮食品を除く総合", b_core, b_core_e),
        brow("補足：2021年第4四半期までの期間で推計", a_imp["res"], a_imp["sample"]),
        "",
        f"**H5b の判定（本推計）：{verdict_b}**",
        "",
        "## 結果の読み方",
        "",
        f"- **需要過剰では説明できない（H5a）**：2021年までの関係から見ると、2022〜2024年の物価上昇のうち需給ギャップで説明できるのは約{a_main['share'] * 100:.0f}%にとどまります。",
        f"- **輸入物価は効いているが、効き方が変わった（H5b）**：全期間では輸入物価の係数は有意に正です。ところが2021年までのデータだけで推計すると、係数は{a_imp['res'].params['imp_lag2']:.4f}（p={a_imp['res'].pvalues['imp_lag2']:.2f}）とほぼゼロで、全期間での有意性は2022年以降の期間がもたらしています。つまり、2022年以降は、輸入コストを消費者物価に転嫁する企業行動が、それ以前とは変わったと考えられます。",
        f"- **そのため、過去の関係を当てはめた予測では、輸入物価を加えても上昇の約{a_imp['share'] * 100:.0f}%しか説明できません。** 2022年以降のインフレは、過去の需給ギャップや輸入物価の関係からは外れた動きです。",
        f"- **需給ギャップの効果は、輸入物価を加えると弱まります**：全期間のモデルに輸入物価を加えると、需給ギャップの係数は{b_res.params['gap_lag4']:.3f}（p={b_res.pvalues['gap_lag4']:.2f}）で有意ではなくなります。H2aの結論はこの点で頑健ではありません。",
        "- 2025年以降も、需給ギャップが小さいにもかかわらずインフレ率は2〜3%台で推移しています。価格転嫁や賃金・期待インフレ率の変化が続いている可能性があり、この点は今後の検証課題です。",
        "",
        "## 四半期ごとの実績と予測（前年同期比、%）",
        "",
        fc.round(2).to_markdown(),
        "",
        "## 図",
        "",
        "![実績と予測](fig1_forecast.png)",
        "",
        "![輸入物価とインフレ率](fig2_import_prices.png)",
        "",
        "## 注意",
        "",
        "- 2021年は携帯電話通信料の大幅な値下げで、物価上昇率が一時的に押し下げられていました。そのため、2021年を基準にした「上昇幅」はやや大きめに出ます。",
        "- 供給ショックによるインフレでも、賃金や期待インフレ率を通じて持続する（二次的効果）可能性があります。H5が支持されても「2022年以降のインフレは無害だった」ことにはなりません。",
        "- 円安の要因（日米金利差など）は、この分析の対象外です。",
        "",
        "## H5a 本推計の詳細（2021年第4四半期まで）",
        "",
        "```",
        str(a_main["res"].summary()),
        "```",
        "",
        "## H5b 本推計の詳細",
        "",
        "```",
        str(b_res.summary()),
        "```",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 図1：実績と予測
    f = fc.loc["2019Q1":] if "2019Q1" in fc.index else fc
    f = pd.DataFrame(
        {
            "実績": df["infl_core_core"],
            "需給ギャップのみのモデル": a_main["forecast"],
            "輸入物価を加えたモデル": a_imp["forecast"],
        }
    ).loc["2019Q1":]
    x = f.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.axhline(0, color="#999", lw=0.8)
    ax.axvspan(pd.Period("2022Q1", freq="Q").to_timestamp(), pd.Period("2024Q4", freq="Q").to_timestamp(how="end"), color="#f4e3e1", alpha=0.6, lw=0)
    ax.plot(x, f["実績"], color="#c0392b", lw=2.5, label="実績")
    ax.plot(x, f["需給ギャップのみのモデル"], color="#2c6fbb", lw=2, ls="--", label="需給ギャップだけで予測（2021年までのデータで推計）")
    ax.plot(x, f["輸入物価を加えたモデル"], color="#e67e22", lw=2, ls=":", label="需給ギャップ＋輸入物価で予測（同上）")
    ax.set_ylabel("インフレ率（生鮮食品及びエネルギーを除く、前年同期比、%）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set_title(f"2022年以降の物価上昇のうち、需給ギャップで説明できるのは約{a_main['share'] * 100:.0f}%", fontsize=14, loc="left")
    fig.text(0.01, 0.01, "網掛けは比較期間（2022–2024年）。出所：総務省「消費者物価指数」、日本銀行「需給ギャップ」「企業物価指数」。作成：japan-fiscal-evidence", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig1_forecast.png", dpi=150)
    plt.close(fig)

    # 図2：輸入物価とインフレ率
    g = df.loc["2000Q1":]
    x = g.index.to_timestamp()
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.axhline(0, color="#999", lw=0.8)
    ax1.plot(x, g["infl_core_core"], color="#c0392b", lw=2, label="インフレ率（生鮮食品及びエネルギーを除く、左軸）")
    ax2 = ax1.twinx()
    ax2.plot(x, g["import_price_yoy"].shift(2), color="#e67e22", lw=1.8, label="輸入物価（円ベース、2四半期前、右軸）")
    ax1.set_ylabel("インフレ率（前年同期比、%）")
    ax2.set_ylabel("輸入物価（前年同期比、%）")
    imp = g["import_price_yoy"].shift(2)
    lo2 = min(-10.0, float(imp.min()) * 1.1)
    hi2 = max(10.0, float(imp.max()) * 1.1)
    ax2.set_ylim(lo2, hi2)
    ax1.set_ylim(lo2 / 10, hi2 / 10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=9, frameon=False)
    ax1.set_title("輸入物価の上昇は、半年ほど遅れて消費者物価に波及するか", fontsize=14, loc="left")
    fig.text(0.01, 0.01, "右軸の目盛りは左軸の10倍。出所：総務省「消費者物価指数」、日本銀行「企業物価指数」", fontsize=8, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "fig2_import_prices.png", dpi=150)
    plt.close(fig)

    print((OUT / "results.md").read_text(encoding="utf-8")[:3000])


if __name__ == "__main__":
    main()
