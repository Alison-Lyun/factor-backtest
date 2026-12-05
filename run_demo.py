"""一键运行：python run_demo.py            （模拟数据，先确认框架能跑通）
            python run_demo.py --source akshare --index 000300 --start 20190101 --end 20241231
            python run_demo.py --source csv --path my_data.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from factorlab import data, evaluate, preprocess, report
from factorlab.factors import FACTORS


def run(panels: dict, out_dir: str, cost: float = 0.0015, n_groups: int = 5) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    close, volume = panels["close"], panels["volume"]
    if close.shape[1] < n_groups * 5:
        raise SystemExit(f"只有 {close.shape[1]} 只股票，分 {n_groups} 组至少需要 {n_groups * 5} 只。"
                         f"请下载更多股票，或用 --groups 减少分组数。")
    dates = evaluate.rebalance_dates(close.index)
    fwd, tradable = evaluate.forward_returns(close, volume, dates)
    log_size = np.log(panels["mktcap"]).loc[fwd.index]
    industry = panels.get("industry")

    rows = {}
    for name, (func, needs, size_neutral) in FACTORS.items():
        if any(k not in panels for k in needs):
            print(f"[跳过] {name}：数据里没有 {needs}")
            continue
        raw = func(panels).loc[fwd.index]
        f = preprocess.prepare(raw, log_size if size_neutral else None, industry)
        ic = evaluate.ic_series(f, fwd)
        try:
            bt = evaluate.quantile_backtest(f, fwd, tradable, n_groups=n_groups, cost=cost)
        except ValueError as e:
            print(f"[跳过] {name}：{e}")
            continue
        rows[name] = evaluate.summarize(ic, bt)
        report.plot_factor(name, ic, bt, out_dir)
    if not rows:
        raise SystemExit("所有因子都因有效股票太少被跳过。请下载更多股票（去掉 --limit 或重新运行补下失败的部分）。")
    summary = pd.DataFrame(rows).T
    summary.to_csv(os.path.join(out_dir, "summary.csv"), encoding="utf-8-sig")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "akshare", "baostock", "csv"], default="synthetic")
    ap.add_argument("--index", default="000300")
    ap.add_argument("--start", default="20190101")
    ap.add_argument("--end", default="20241231")
    ap.add_argument("--path")
    ap.add_argument("--limit", type=int, help="只下载前 N 只成分股，用于快速试跑")
    ap.add_argument("--cost", type=float, default=0.0015, help="单边交易成本率")
    ap.add_argument("--groups", type=int, default=5, help="分层回测的组数")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()

    if a.source == "synthetic":
        df = data.make_synthetic()
        print("使用模拟数据：只有 value_ep 是植入的真信号，其余因子应接近 0。结果不代表真实市场。\n")
    elif a.source == "akshare":
        df = data.load_akshare(a.index, a.start, a.end, limit=a.limit)
    elif a.source == "baostock":
        df = data.load_baostock(a.index, a.start, a.end, limit=a.limit)
    else:
        df = data.load_csv(a.path)

    summary = run(data.to_panels(df), a.out, cost=a.cost, n_groups=a.groups)
    pd.set_option("display.width", 250)
    print(report.format_table(summary).to_string())
    print(f"\n图和 summary.csv 已保存到 {a.out}/")
