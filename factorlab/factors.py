"""因子库。

约定：每个函数返回 日期×股票 的宽表，t 日的值只用到 t 日收盘及之前的数据；
方向已统一为“数值越大，预期收益越高”。
新增因子：写一个同样签名的函数，登记到 FACTORS 里即可。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_12_1(p: dict) -> pd.DataFrame:
    """12-1 动量：过去 12 个月收益，跳过最近 1 个月。"""
    c = p["close"]
    return c.shift(21) / c.shift(252) - 1


def reversal_1m(p: dict) -> pd.DataFrame:
    """1 个月反转：过去 21 日涨得多的，预期之后回落。"""
    c = p["close"]
    return -(c / c.shift(21) - 1)


def reversal_5d(p: dict) -> pd.DataFrame:
    """5 个交易日反转，可与 21 日反转比较信号及换手。"""
    close = p["close"]
    return -(close / close.shift(5) - 1)


def low_volatility(p: dict) -> pd.DataFrame:
    """低波动：过去 60 日日收益标准差，取负。"""
    return -p["ret"].rolling(60, min_periods=40).std()


def low_turnover(p: dict) -> pd.DataFrame:
    """低换手：过去 20 日平均换手率，取负。"""
    to = p["amount"] / p["mktcap"]
    return -to.rolling(20, min_periods=10).mean()


def illiquidity(p: dict) -> pd.DataFrame:
    """Amihud 非流动性：|日收益| ÷ 成交额 的 20 日均值。"""
    amt = p["amount"].where(p["amount"] > 0)
    return (p["ret"].abs() / amt).rolling(20, min_periods=10).mean() * 1e8


def small_size(p: dict) -> pd.DataFrame:
    """小市值：对数流通市值，取负。"""
    return -np.log(p["mktcap"])


def value_ep(p: dict) -> pd.DataFrame:
    """盈利收益率 E/P（需要数据里有 ep 列；模拟数据中它是被植入的真信号）。"""
    return p["ep"]


# 名称 → (函数, 需要的数据列, 是否做市值中性化)
FACTORS = {
    "momentum_12_1": (momentum_12_1, ["close"], True),
    "reversal_1m": (reversal_1m, ["close"], True),
    "reversal_5d": (reversal_5d, ["close"], True),
    "low_volatility": (low_volatility, ["ret"], True),
    "low_turnover": (low_turnover, ["amount", "mktcap"], True),
    "illiquidity": (illiquidity, ["ret", "amount"], True),
    "small_size": (small_size, ["mktcap"], False),
    "value_ep": (value_ep, ["ep"], True),
}
