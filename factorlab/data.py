"""数据层：模拟数据、akshare 真实数据、本地 CSV。

统一的长表格式（一行 = 一只股票的一个交易日）：
    date, code, close, volume, amount, mktcap [, industry, ep ...]
close 必须是复权价；停牌日 volume 为 0。
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

REQUIRED = ["date", "code", "close", "volume", "amount", "mktcap"]
# BaoStock keeps the pre-renaming adjustment series under the old ticker.
# AVIC Chengdu changed 300114 to 302132 after this backtest window.
BAOSTOCK_PRE_RENAME = {"302132": ("20250217", "sz.300114")}


def make_synthetic(n_stocks: int = 300, start: str = "2018-01-01", end: str = "2024-12-31",
                   seed: int = 0, signal_strength: float = 0.0004) -> pd.DataFrame:
    """生成模拟行情，用来验证框架本身是否正确。

    数据里人为植入了一个真信号：`ep` 越高，下一日的预期收益越高。
    其余量价因子在这份数据上没有预测能力。所以正确的框架应当
    报告 value_ep 显著有效，而其他因子接近 0。
    这些结果不代表真实市场。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    codes = [f"S{i:04d}" for i in range(N)]

    mkt = rng.normal(0.0003, 0.010, T)
    beta = rng.uniform(0.6, 1.4, N)
    rho = 0.995
    ep = np.empty((T, N))
    ep[0] = rng.normal(size=N)
    for t in range(1, T):
        ep[t] = rho * ep[t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(size=N)

    ret = mkt[:, None] * beta[None, :] + rng.normal(0, 0.02, (T, N))
    ret[1:] += signal_strength * ep[:-1]          # 只用前一日的 ep，没有前视
    suspended = rng.random((T, N)) < 0.005
    suspended[0] = False
    ret[suspended] = 0.0

    close = 10 * np.exp(rng.normal(0, 0.5, N))[None, :] * np.cumprod(1 + ret, axis=0)
    shares = np.exp(rng.normal(20, 1.0, N))
    turnover = np.exp(rng.normal(-4.5, 0.6, (T, N)))
    volume = turnover * shares[None, :]
    volume[suspended] = 0.0
    industry = rng.integers(0, 10, N)

    df = pd.DataFrame({
        "date": np.repeat(dates.values, N),
        "code": np.tile(codes, T),
        "close": close.ravel(),
        "volume": volume.ravel(),
        "amount": (volume * close).ravel(),
        "mktcap": (close * shares[None, :]).ravel(),
        "industry": np.tile([f"I{k}" for k in industry], T),
        "ep": ep.ravel(),
    })
    return df


def load_csv(path: str) -> pd.DataFrame:
    """读取自己准备的数据（CSV 或 parquet），列名需符合本文件顶部的格式。"""
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, dtype={"code": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少这些列：{missing}")
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_akshare(index: str = "000300", start: str = "20190101", end: str = "20241231",
                 cache_dir: str = "data_cache", pause: float = 0.3, limit: int | None = None) -> pd.DataFrame:
    """用 akshare 下载指数成分股的后复权日线，并缓存到本地。

    两个已知的局限：
    1. 用的是“当前”成分股回看历史，已退市或被调出的股票不在其中，
       有幸存者偏差，回测结果会偏乐观。
    2. 流通市值是用 成交额 ÷ 换手率 反推的近似值。
    """
    import akshare as ak

    os.makedirs(cache_dir, exist_ok=True)
    cons = ak.index_stock_cons_csindex(symbol=index)
    codes = cons["成分券代码"].astype(str).str.zfill(6).tolist()
    if limit:
        codes = codes[:limit]

    frames, failed = [], []
    for i, code in enumerate(codes, 1):
        path = os.path.join(cache_dir, f"{code}_{start}_{end}.csv")
        if os.path.exists(path):
            raw = pd.read_csv(path)
        else:
            raw = None
            for attempt in range(3):              # 网络偶尔会断，重试 3 次
                try:
                    raw = ak.stock_zh_a_hist_em(symbol=code, period="daily", start_date=start,
                                                end_date=end, adjust="hfq")
                    break
                except Exception as e:
                    err = str(e)[:80]
                    time.sleep(2 * (attempt + 1))
            if raw is None:                       # 单只失败不影响整体
                failed.append(code)
                print(f"[跳过] {code}: {err}")
                continue
            raw.to_csv(path, index=False)
            time.sleep(pause)
        if raw.empty:
            continue
        d = pd.DataFrame({
            "date": pd.to_datetime(raw["日期"]),
            "code": code,
            "close": raw["收盘"].astype(float),
            "volume": raw["成交量"].astype(float),
            "amount": raw["成交额"].astype(float),
        })
        to = raw["换手率"].astype(float) / 100.0
        d["mktcap"] = (d["amount"] / to.where(to > 0)).ffill()
        frames.append(d)
        if i % 50 == 0:
            print(f"已下载 {i}/{len(codes)}")
    if not frames:
        raise RuntimeError("没有下载到任何数据，请检查网络或 akshare 版本。")
    if failed:
        print(f"共 {len(failed)} 只下载失败。已下载的都缓存在 {cache_dir}/，重新运行同一条命令会只补下失败的部分。")
    return pd.concat(frames, ignore_index=True)


def load_baostock(index: str, start: str, end: str, limit: int | None = None) -> pd.DataFrame:
    """以中证当前成分股为股票池，使用 BaoStock 后复权行情。"""
    import akshare as ak
    import baostock as bs
    from pathlib import Path

    cache = Path("data_cache") / "baostock"
    cache.mkdir(parents=True, exist_ok=True)
    universe_file = cache / f"{index}_constituents.csv"
    if not universe_file.exists():
        ak.index_stock_cons_csindex(symbol=index).to_csv(universe_file, index=False)
    universe = pd.read_csv(universe_file, dtype={"成分券代码": str})
    codes = universe["成分券代码"].str.zfill(6).drop_duplicates().tolist()
    codes = codes[:limit]
    start_day, end_day = (pd.Timestamp(value).strftime("%Y-%m-%d") for value in (start, end))
    frames, no_history, failed = [], [], []
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock 登录失败：{login.error_msg}")
    try:
        for i, code in enumerate(codes, 1):
            path = cache / f"{code}_{start}_{end}.csv"
            try:
                rename_date, old_symbol = BAOSTOCK_PRE_RENAME.get(code, ("", ""))
                symbol = old_symbol if old_symbol and end < rename_date else ("sh." if code.startswith("6") else "sz.") + code
                raw = pd.read_csv(path) if path.exists() else pd.DataFrame()
                needs_download = raw.empty
                if needs_download:
                    for attempt in range(3):
                        result = bs.query_history_k_data_plus(
                            symbol, "date,close,volume,amount,turn,tradestatus,adjustflag",
                            start_date=start_day, end_date=end_day, frequency="d", adjustflag="1",
                        )
                        raw = result.get_data()
                        if result.error_code == "0":
                            break
                        if attempt < 2:
                            time.sleep(attempt + 1)
                            bs.login()
                    else:
                        raise RuntimeError(result.error_msg)
                if raw.empty:
                    no_history.append(code)
                else:
                    adjusted = raw["adjustflag"].astype(str).eq("1")
                    # Some IPO series include an unadjusted leading row. Use
                    # only the consecutive adjusted history after that row.
                    adjusted_start = adjusted.to_numpy().argmax()
                    if not adjusted.any() or not adjusted.iloc[adjusted_start:].all():
                        raise ValueError("未返回后复权数据")
                    if adjusted_start:
                        print(f"[行情说明] {code}: 排除 {adjusted_start} 条开头的未复权记录", flush=True)
                        raw = raw.iloc[adjusted_start:]
                    if needs_download:
                        pending = path.with_suffix(".tmp")
                        raw.to_csv(pending, index=False)
                        pending.replace(path)
                    d = raw[["date", "close", "volume", "amount"]].copy()
                    d["date"] = pd.to_datetime(d["date"])
                    d["code"] = code
                    for field in ("close", "volume", "amount"):
                        d[field] = pd.to_numeric(d[field], errors="coerce")
                    d["volume"] = d["volume"].where(pd.to_numeric(raw["tradestatus"]) == 1, 0)
                    turnover = pd.to_numeric(raw["turn"], errors="coerce") / 100
                    d["mktcap"] = (d["amount"] / turnover.where(turnover > 0)).ffill()
                    frames.append(d)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                failed.append(code)
                print(f"[下载失败] {code}: {exc}", flush=True)
            if i % 25 == 0:
                print(f"已检查 {i}/{len(codes)} 只股票", flush=True)
    finally:
        bs.logout()
    print(f"股票池 {len(codes)} 只，有历史行情 {len(frames)} 只，区间无行情 {len(no_history)} 只 {no_history}，失败 {len(failed)} 只 {failed}", flush=True)
    if failed:
        raise RuntimeError("部分行情下载失败。请重跑命令补齐缓存，再生成结果。")
    if not frames:
        raise RuntimeError("所选股票在区间内无行情")
    return pd.concat(frames, ignore_index=True)


def to_panels(df: pd.DataFrame) -> dict:
    """长表 → 宽表字典。每张宽表的行是日期、列是股票代码。"""
    df = df.sort_values(["date", "code"])
    panels = {}
    for col in df.columns:
        if col in ("date", "code", "industry"):
            continue
        panels[col] = df.pivot(index="date", columns="code", values=col)
    close = panels["close"]
    volume = panels["volume"].reindex_like(close).fillna(0.0)
    panels["volume"] = volume
    panels["close"] = close.ffill()               # 停牌日沿用上一个收盘价
    panels["mktcap"] = panels["mktcap"].ffill()
    panels["ret"] = panels["close"].pct_change(fill_method=None)
    if "industry" in df.columns:
        panels["industry"] = df.drop_duplicates("code", keep="last").set_index("code")["industry"]
    return panels
