import pandas as pd
import numpy as np

def parameter_sweep(
    zscore,
    returns,
    ticker1,
    ticker2,
    beta,
    entry_range=None,
    exit_range=None,
    commission_per_trade=0.001,   # 0.1% per trade as default
    slippage_per_trade=0.0002     # 0.02% slippage as default
):
    if entry_range is None:
        entry_range = np.arange(0.5, 2.05, 0.15)
    if exit_range is None:
        exit_range = np.arange(0.05, 0.55, 0.05)

    results = []

    for entry in entry_range:
        for exit in exit_range:
            signals = pd.Series(0, index=zscore.index)
            signals[zscore < -entry] = 1
            signals[zscore > entry] = -1
            signals[(zscore < exit) & (zscore > -exit)] = 0
            positions = signals.replace(0, np.nan).ffill().fillna(0)
            positions = positions.reindex(returns.index).fillna(0)
            if positions.iloc[-1] != 0:
                positions.iloc[-1] = 0

            strat_ret = positions * (returns[ticker1] - beta * returns[ticker2])

            # --- Transaction costs ---
            # Cost per trade = commission + slippage
            # Only apply cost when position changes (entry/exit/reversal)
            trades = positions.diff().abs() > 0
            num_trades = int(trades.sum() // 2)
            total_costs = (commission_per_trade + slippage_per_trade) * trades.sum()

            # Subtract costs from returns *on trade days only*
            strat_ret_adj = strat_ret.copy()
            strat_ret_adj[trades] -= (commission_per_trade + slippage_per_trade)

            mean_daily = strat_ret_adj.mean()
            std_daily = strat_ret_adj.std()
            sharpe = mean_daily / std_daily * np.sqrt(252) if std_daily > 0 else 0

            results.append({
                "entry": entry,
                "exit": exit,
                "sharpe": sharpe,
                "num_trades": num_trades,
                "total_costs": total_costs
            })

    results_df = pd.DataFrame(results)
    return results_df