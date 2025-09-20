import yfinance as yf
import pandas as pd
import statsmodels.api as sm
import numpy as np

def backtest_pair(
    ticker1, ticker2, start, end, entry, exit, commission=0.001, slippage=0.0002
):
    data = yf.download([ticker1, ticker2], start=start, end=end, auto_adjust=True)
    data = data.xs('Close', axis=1, level=0)[[ticker1, ticker2]].dropna()
    returns = data.pct_change().dropna()

    X = data[ticker2]
    Y = data[ticker1]
    X_with_const = sm.add_constant(X)
    model = sm.OLS(Y, X_with_const)
    results = model.fit()
    beta = results.params[ticker2]
    spread = Y - beta * X
    zscore = (spread - spread.mean()) / spread.std()

    signals = pd.Series(0, index=zscore.index)
    signals[zscore < -entry] = 1
    signals[zscore > entry] = -1
    signals[(zscore < exit) & (zscore > -exit)] = 0
    positions = signals.replace(0, np.nan).ffill().fillna(0)
    positions = positions.reindex(returns.index).fillna(0)
    if positions.iloc[-1] != 0:
        positions.iloc[-1] = 0

    strat_ret = positions * (returns[ticker1] - beta * returns[ticker2])
    trade_days = positions.diff().abs() > 0
    per_trade_cost = commission + slippage
    strat_ret_after_cost = strat_ret.copy()
    strat_ret_after_cost[trade_days] -= per_trade_cost

    cum_pnl = (1 + strat_ret_after_cost).cumprod()
    mean_daily = strat_ret_after_cost.mean()
    std_daily = strat_ret_after_cost.std()
    sharpe = mean_daily / std_daily * np.sqrt(252) if std_daily > 0 else 0
    num_trades = int(trade_days.sum() // 2)
    final_pnl = cum_pnl.iloc[-1]

    return {
        "Pair": f"{ticker1}/{ticker2}",
        "Sharpe": sharpe,
        "Final PnL": final_pnl,
        "Num Trades": num_trades,
        "Start": start,
        "End": end
    }