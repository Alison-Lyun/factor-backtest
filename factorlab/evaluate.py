"""因子评价：调仓日、未来收益、IC、分层回测、汇总指标。

时间约定（避免前视偏差的关键）：
    t 日收盘后算出因子 → t+1 日收盘买入 → 持有到下一个调仓日的次日收盘。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """每月最后一个交易日。"""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).last().values)


def forward_returns(close: pd.DataFrame, volume: pd.DataFrame, dates: pd.DatetimeIndex, lag: int = 1):
    """返回 (未来收益, 可交易标记)，行是调仓日。

    未来收益 = close[下个调仓日+lag] / close[本调仓日+lag] - 1
    可交易   = 买入当天有成交量（停牌的买不进）
    """
    pos = close.index.get_indexer(dates)
    entry, exit_ = pos[:-1] + lag, pos[1:] + lag
    keep = exit_ < len(close)
    entry, exit_, d = entry[keep], exit_[keep], dates[:-1][keep]
    fwd = pd.DataFrame(close.values[exit_] / close.values[entry] - 1, index=d, columns=close.columns)
    tradable = pd.DataFrame(volume.values[entry] > 0, index=d, columns=close.columns)
    return fwd, tradable


def ic_series(factor: pd.DataFrame, fwd: pd.DataFrame, min_names: int = 10) -> pd.Series:
    """Rank IC：每个调仓日，因子排名与未来收益排名的相关系数。"""
    out = {}
    for dt in fwd.index:
        f, r = factor.loc[dt], fwd.loc[dt]
        ok = f.notna() & r.notna()
        if ok.sum() >= min_names:
            out[dt] = f[ok].rank().corr(r[ok].rank())
    return pd.Series(out, name="ic")


def quantile_backtest(factor: pd.DataFrame, fwd: pd.DataFrame, tradable: pd.DataFrame,
                      n_groups: int = 5, cost: float = 0.0015) -> dict:
    """按因子值分 n 组等权持有。

    cost 是单边交易成本率（佣金+印花税+滑点的合计估计），
    每期成本 = 买卖成交额占组合的比例 × cost。
    简化之处：换手按目标权重计算，没有考虑持有期内的权重漂移，也没有处理涨跌停。
    """
    groups, traded, prev_w = {}, {}, None
    for dt in fwd.index:
        f, r = factor.loc[dt], fwd.loc[dt]
        ok = f.notna() & r.notna() & tradable.loc[dt]
        if ok.sum() < n_groups * 5:
            continue
        q = pd.qcut(f[ok].rank(method="first"), n_groups, labels=False)
        groups[dt] = r[ok].groupby(q).mean()
        groups[dt]["universe"] = r[ok].mean()
        top = q.index[q == n_groups - 1]
        w = pd.Series(1.0 / len(top), index=top)
        traded[dt] = 1.0 if prev_w is None else w.subtract(prev_w, fill_value=0).abs().sum()
        prev_w = w
    if not groups:
        raise ValueError(f"没有任何一期凑够 {n_groups * 5} 只有效股票，无法分 {n_groups} 组。")
    g = pd.DataFrame(groups).T
    g.columns = [f"G{int(c) + 1}" if c != "universe" else c for c in g.columns]
    top_col, bot_col = f"G{n_groups}", "G1"
    traded = pd.Series(traded)
    return {
        "groups": g,
        "top_gross": g[top_col],
        "top_net": g[top_col] - traded * cost,
        "long_short": g[top_col] - g[bot_col],
        "excess_net": g[top_col] - traded * cost - g["universe"],
        "traded": traded,
    }


def perf_stats(r: pd.Series, periods_per_year: int = 12) -> dict:
    r = r.dropna()
    nav = (1 + r).cumprod()
    ann = nav.iloc[-1] ** (periods_per_year / len(r)) - 1
    vol = r.std() * np.sqrt(periods_per_year)
    mdd = (nav / nav.cummax() - 1).min()
    return {"ann_return": ann, "ann_vol": vol, "sharpe": ann / vol if vol > 0 else np.nan, "max_drawdown": mdd}


def summarize(ic: pd.Series, bt: dict) -> dict:
    n = len(ic)
    icir = ic.mean() / ic.std()
    ls, top, ex = perf_stats(bt["long_short"]), perf_stats(bt["top_net"]), perf_stats(bt["excess_net"])
    return {
        "periods": n,
        "ic_mean": ic.mean(),
        "icir": icir,
        "ic_tstat": icir * np.sqrt(n),
        "ic_win_rate": (ic > 0).mean(),
        "long_short_ann": ls["ann_return"],
        "long_short_sharpe": ls["sharpe"],
        "top_net_ann": top["ann_return"],
        "top_excess_net_ann": ex["ann_return"],
        "top_max_drawdown": top["max_drawdown"],
        "top_turnover_per_period": bt["traded"].iloc[1:].mean() / 2,
    }
