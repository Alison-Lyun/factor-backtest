# factor-backtest：A 股单因子测试框架

一个小而完整的因子研究流程：读数据 → 算因子 → 去极值、中性化、标准化 → Rank IC → 分层回测（含交易成本）→ 汇总表和图。

## 怎么运行

需要 Python 3.10 或以上。

```bash
pip install -r requirements.txt

# 1. 先用模拟数据确认框架能跑通（几秒钟）
python run_demo.py

# 2. 跑测试
python -m pytest -q

# 3. 换成真实数据：沪深 300 成分股
python run_demo.py --source baostock --index 000300 --start 20190101 --end 20241231 --out output/csi300
```

结果在 `output/` 里：`summary.csv` 是汇总表，每个因子一张图。

真实数据使用中证指数的当前成分股名单和 BaoStock 后复权日线。名单和行情缓存在 `data_cache/baostock/`。下载有错误时，程序会报告失败代码并停止生成结果。重跑会复用已有缓存。想快速试跑可以加 `--limit 60`。也可用 `--source akshare` 请求东方财富行情。

## 模拟数据的结果怎么读

模拟数据里只植入了一个真信号（`value_ep`），其余因子在这份数据上没有预测能力。所以正确的输出是：`value_ep` 的 IC 明显为正、t 值很高，其他因子的 t 值都在 ±3 以内。这一步验证的是框架本身没有算错，**结果不代表真实市场**。

## 汇总表各列的含义

| 列 | 含义 |
|---|---|
| periods | 参与计算的月份数 |
| ic_mean | Rank IC 的均值：因子排名与下月收益排名的相关系数 |
| icir | IC 均值 ÷ IC 标准差 |
| ic_tstat | IC 均值的 t 值，绝对值大于 2 才算初步显著 |
| ic_win_rate | IC 为正的月份占比 |
| long_short_ann | 最高组减最低组的年化收益（未扣成本） |
| long_short_sharpe | 多空组合的夏普比率 |
| top_net_ann | 最高组扣除交易成本后的年化收益 |
| top_excess_net_ann | 最高组扣成本后相对全样本等权的年化超额 |
| top_max_drawdown | 最高组的最大回撤 |
| top_turnover_per_period | 最高组每月的单边换手率 |

## 时间约定

t 日（每月最后一个交易日）收盘后算出因子，t+1 日收盘买入，持有到下个调仓日的次日收盘。因子在 t 日的值只用到 t 日及之前的数据，`tests/test_core.py` 里有一条测试专门检查这一点。

## 怎么加自己的因子

本项目新增 `reversal_5d`（过去 5 个交易日收益取负，做市值中性化），使用与 21 日反转相同的分组频率和成本。可继续在 `factorlab/factors.py` 中定义因子并登记到 `FACTORS`：

```python
def my_factor(p):
    # p["close"]、p["ret"]、p["volume"]、p["amount"]、p["mktcap"] 都是 日期×股票 的宽表
    return -(p["close"] / p["close"].shift(5) - 1)      # 例：5 日反转

FACTORS["my_factor"] = (my_factor, ["close"], True)     # True 表示做市值中性化
```

## 已知的局限

- **幸存者偏差**：akshare 数据用的是当前成分股回看历史，已退市或被调出指数的股票不在其中，回测结果会偏乐观。
- **没有处理涨跌停**：涨停买不进、跌停卖不出的情况没有模拟，只剔除了买入日停牌的股票。
- **换手是近似值**：按目标权重计算，没有考虑持有期内的权重漂移。
- **流通市值是近似值**：用成交额 ÷ 换手率反推，受成交均价和换手率精度影响。
- **没有行业数据**：真实数据没有行业字段。
- **没有基本面因子**：真实数据目前只有量价因子；`value_ep` 需要自己准备带 `ep` 列的数据。
- **交易成本**：默认单边 0.15%，是佣金、印花税和滑点的粗略合计，可用 `--cost` 调整。

这些局限正好是后续可以做的改进，面试时讲清楚你知道哪里不严谨，比结果好看更重要。

## 目录

```
factorlab/
  data.py        数据：模拟、BaoStock、AkShare、本地 CSV
  factors.py     因子库
  preprocess.py  去极值、中性化、标准化
  evaluate.py    调仓日、未来收益、IC、分层回测、汇总
  report.py      表格和图
run_demo.py      一键运行
tests/           8 条测试
```
