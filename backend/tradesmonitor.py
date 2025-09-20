import pandas as pd

def get_trades_df(positions, zscore, data, ticker1, ticker2, beta):
    trade_changes = positions.diff().fillna(0)
    trade_entries = trade_changes[trade_changes != 0].index

    trades = []
    last_trade = None

    for date in trade_entries:
        prev_pos = positions.shift(1).loc[date] if date != positions.index[0] else 0
        curr_pos = positions.loc[date]

        # If changing from long to short, or short to long
        if prev_pos in [1, -1] and curr_pos in [1, -1] and prev_pos != curr_pos:
            # Close previous trade
            if last_trade is not None:
                last_trade["Exit Date"] = date
                last_trade["Exit Z-Score"] = zscore.loc[date]
                last_trade["Exit " + ticker1] = data[ticker1].loc[date]
                last_trade["Exit " + ticker2] = data[ticker2].loc[date]
                entry_idx = last_trade["Entry Date"]
                exit_idx = date
                direction = last_trade["Direction"]
                if direction == "Long":
                    pnl = ((data[ticker1].loc[exit_idx] - data[ticker1].loc[entry_idx]) -
                           beta * (data[ticker2].loc[exit_idx] - data[ticker2].loc[entry_idx]))
                else:
                    pnl = -((data[ticker1].loc[exit_idx] - data[ticker1].loc[entry_idx]) -
                            beta * (data[ticker2].loc[exit_idx] - data[ticker2].loc[entry_idx]))
                last_trade["PnL"] = pnl
                last_trade["Holding Time"] = (exit_idx - entry_idx).days
                trades.append(last_trade)
                last_trade = None
            # Open new trade in opposite direction
            last_trade = {
                "Entry Date": date,
                "Direction": "Long" if curr_pos == 1 else "Short",
                "Entry Z-Score": zscore.loc[date],
                "Entry " + ticker1: data[ticker1].loc[date],
                "Entry " + ticker2: data[ticker2].loc[date]
            }

        # If going from 0 to +1 or -1: open new trade
        elif prev_pos == 0 and curr_pos in [1, -1]:
            last_trade = {
                "Entry Date": date,
                "Direction": "Long" if curr_pos == 1 else "Short",
                "Entry Z-Score": zscore.loc[date],
                "Entry " + ticker1: data[ticker1].loc[date],
                "Entry " + ticker2: data[ticker2].loc[date]
            }
        # If going from +1/-1 to 0: close trade
        elif prev_pos in [1, -1] and curr_pos == 0 and last_trade is not None:
            last_trade["Exit Date"] = date
            last_trade["Exit Z-Score"] = zscore.loc[date]
            last_trade["Exit " + ticker1] = data[ticker1].loc[date]
            last_trade["Exit " + ticker2] = data[ticker2].loc[date]
            entry_idx = last_trade["Entry Date"]
            exit_idx = date
            direction = last_trade["Direction"]
            if direction == "Long":
                pnl = ((data[ticker1].loc[exit_idx] - data[ticker1].loc[entry_idx]) -
                       beta * (data[ticker2].loc[exit_idx] - data[ticker2].loc[entry_idx]))
            else:
                pnl = -((data[ticker1].loc[exit_idx] - data[ticker1].loc[entry_idx]) -
                        beta * (data[ticker2].loc[exit_idx] - data[ticker2].loc[entry_idx]))
            last_trade["PnL"] = pnl
            last_trade["Holding Time"] = (exit_idx - entry_idx).days
            trades.append(last_trade)
            last_trade = None

    # Close any open trade at the end
    if last_trade is not None:
        last_trade["Exit Date"] = positions.index[-1]
        last_trade["Exit Z-Score"] = zscore.iloc[-1]
        last_trade["Exit " + ticker1] = data[ticker1].iloc[-1]
        last_trade["Exit " + ticker2] = data[ticker2].iloc[-1]
        entry_idx = last_trade["Entry Date"]
        exit_idx = positions.index[-1]
        direction = last_trade["Direction"]
        if direction == "Long":
            pnl = ((data[ticker1].loc[exit_idx] - data[ticker1].loc[entry_idx]) -
                   beta * (data[ticker2].loc[exit_idx] - data[ticker2].loc[entry_idx]))
        else:
            pnl = -((data[ticker1].loc[exit_idx] - data[ticker1].loc[entry_idx]) -
                    beta * (data[ticker2].loc[exit_idx] - data[ticker2].loc[entry_idx]))
        last_trade["PnL"] = pnl
        last_trade["Holding Time"] = (exit_idx - entry_idx).days
        trades.append(last_trade)

    if trades:
        trades_df = pd.DataFrame(trades)
    else:
        trades_df = pd.DataFrame(columns=[
            "Entry Date", "Exit Date", "Direction", "Entry Z-Score", "Exit Z-Score",
            "Entry " + ticker1, "Exit " + ticker1, "Entry " + ticker2, "Exit " + ticker2, "PnL", "Holding Time"
        ])
    return trades_df



