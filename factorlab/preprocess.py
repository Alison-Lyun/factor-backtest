"""因子预处理：去极值 → 中性化 → 标准化。都是逐日在截面上做。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize_mad(f: pd.DataFrame, n: float = 5.0) -> pd.DataFrame:
    """MAD 去极值：把偏离中位数超过 n 倍 MAD 的值拉回边界。"""
    med = f.median(axis=1)
    mad = f.sub(med, axis=0).abs().median(axis=1) * 1.4826
    return f.clip(lower=med - n * mad, upper=med + n * mad, axis=0)


def zscore(f: pd.DataFrame) -> pd.DataFrame:
    return f.sub(f.mean(axis=1), axis=0).div(f.std(axis=1).replace(0, np.nan), axis=0)


def neutralize(f: pd.DataFrame, log_size: pd.DataFrame | None = None,
               industry: pd.Series | None = None) -> pd.DataFrame:
    """对市值和行业做截面回归，取残差。两者都可以不传。"""
    if log_size is None and industry is None:
        return f
    dummies = None
    if industry is not None:
        dummies = pd.get_dummies(industry.reindex(f.columns), drop_first=True).astype(float)
    out = pd.DataFrame(np.nan, index=f.index, columns=f.columns)
    for dt in f.index:
        y = f.loc[dt]
        cols = [pd.Series(1.0, index=f.columns, name="const")]
        if log_size is not None:
            cols.append(log_size.loc[dt].rename("size"))
        X = pd.concat(cols, axis=1)
        if dummies is not None:
            X = pd.concat([X, dummies], axis=1)
        ok = y.notna() & X.notna().all(axis=1)
        if ok.sum() < X.shape[1] + 10:
            continue
        Xv, yv = X[ok].values, y[ok].values
        beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
        out.loc[dt, ok.index[ok]] = yv - Xv @ beta
    return out


def prepare(f: pd.DataFrame, log_size: pd.DataFrame | None = None,
            industry: pd.Series | None = None) -> pd.DataFrame:
    f = winsorize_mad(f)
    f = neutralize(f, log_size, industry)
    return zscore(f)
