import numpy as np
import pandas as pd
import pytest

from factorlab import data, evaluate, preprocess
from factorlab.factors import FACTORS
from run_demo import run


@pytest.fixture(scope="module")
def panels():
    return data.to_panels(data.make_synthetic(n_stocks=200, start="2019-01-01", end="2023-12-31", seed=1))


def test_forward_return_alignment():
    idx = pd.bdate_range("2024-01-01", "2024-03-29")
    close = pd.DataFrame({"A": np.arange(1.0, len(idx) + 1)}, index=idx)
    vol = pd.DataFrame(1.0, index=idx, columns=["A"])
    dates = evaluate.rebalance_dates(idx)
    fwd, _ = evaluate.forward_returns(close, vol, dates)
    i0, i1 = idx.get_loc(dates[0]), idx.get_loc(dates[1])
    # 1 月底出信号 → 次日买入 → 2 月底的次日卖出
    assert fwd.index[0] == dates[0]
    assert fwd.iloc[0, 0] == pytest.approx(close.iloc[i1 + 1, 0] / close.iloc[i0 + 1, 0] - 1)
    # 3 个调仓日本应有 2 期；第 2 期要在 3 月底的次日卖出，数据里没有这一天，所以被丢弃
    assert len(fwd) == 1


def test_no_lookahead_in_factors(panels):
    cut = panels["close"].index[600]
    rng = np.random.default_rng(0)
    p2 = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in panels.items()}
    after = p2["close"].index > cut
    for k in ("close", "amount", "mktcap", "ep"):
        p2[k].loc[after] = p2[k].loc[after] * rng.uniform(0.5, 1.5, size=p2[k].loc[after].shape)
    p2["ret"] = p2["close"].pct_change(fill_method=None)
    for name, (func, _, _) in FACTORS.items():
        a, b = func(panels).loc[:cut], func(p2).loc[:cut]
        pd.testing.assert_frame_equal(a, b, obj=name)


def test_untradable_stocks_excluded():
    idx = pd.bdate_range("2024-01-01", "2024-04-30")
    cols = [f"S{i}" for i in range(40)]
    rng = np.random.default_rng(0)
    close = pd.DataFrame(np.cumprod(1 + rng.normal(0, 0.01, (len(idx), 40)), axis=0), index=idx, columns=cols)
    vol = pd.DataFrame(1.0, index=idx, columns=cols)
    dates = evaluate.rebalance_dates(idx)
    entry_day = idx[idx.get_loc(dates[0]) + 1]
    vol.loc[entry_day, "S0"] = 0.0
    fwd, tradable = evaluate.forward_returns(close, vol, dates)
    assert not tradable.loc[dates[0], "S0"]
    assert tradable.loc[dates[0]].sum() == 39


def test_cost_is_deducted_correctly(panels):
    close, volume = panels["close"], panels["volume"]
    dates = evaluate.rebalance_dates(close.index)
    fwd, tradable = evaluate.forward_returns(close, volume, dates)
    f = preprocess.prepare(panels["ep"].loc[fwd.index])
    bt = evaluate.quantile_backtest(f, fwd, tradable, cost=0.002)
    assert bt["traded"].iloc[0] == 1.0                      # 第一期全额建仓
    assert ((bt["traded"] >= 0) & (bt["traded"] <= 2)).all()
    np.testing.assert_allclose(bt["top_gross"] - bt["top_net"], bt["traded"] * 0.002)


def test_neutralize_removes_size_exposure(panels):
    dates = evaluate.rebalance_dates(panels["close"].index)[20:30]
    log_size = np.log(panels["mktcap"]).loc[dates]
    f = preprocess.neutralize(log_size * 2 + panels["ep"].loc[dates], log_size, panels["industry"])
    for dt in dates:
        assert abs(f.loc[dt].corr(log_size.loc[dt])) < 1e-8


def test_planted_signal_is_found_and_noise_is_not(panels, tmp_path):
    summary = run(panels, str(tmp_path))
    assert summary.loc["value_ep", "ic_mean"] > 0.04
    assert summary.loc["value_ep", "ic_tstat"] > 4
    assert summary.loc["value_ep", "long_short_ann"] > 0.05
    others = summary.drop(index="value_ep")
    assert (others["ic_tstat"].abs() < 3).all(), others["ic_tstat"]


def test_random_factor_has_no_ic(panels):
    close, volume = panels["close"], panels["volume"]
    dates = evaluate.rebalance_dates(close.index)
    fwd, _ = evaluate.forward_returns(close, volume, dates)
    rng = np.random.default_rng(42)
    noise = pd.DataFrame(rng.normal(size=fwd.shape), index=fwd.index, columns=fwd.columns)
    ic = evaluate.ic_series(noise, fwd)
    assert abs(ic.mean() / ic.std() * np.sqrt(len(ic))) < 3


def test_too_few_stocks_gives_clear_error():
    idx = pd.bdate_range("2024-01-01", "2024-04-30")
    cols = [f"S{i}" for i in range(6)]
    rng = np.random.default_rng(0)
    close = pd.DataFrame(np.cumprod(1 + rng.normal(0, 0.01, (len(idx), 6)), axis=0), index=idx, columns=cols)
    vol = pd.DataFrame(1.0, index=idx, columns=cols)
    fwd, tradable = evaluate.forward_returns(close, vol, evaluate.rebalance_dates(idx))
    with pytest.raises(ValueError):
        evaluate.quantile_backtest(close.loc[fwd.index], fwd, tradable, n_groups=5)
