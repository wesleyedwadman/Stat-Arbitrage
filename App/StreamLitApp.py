import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.graph_objs as go
import plotly.express as px
from datetime import date
from backend import backtest_pair, parameter_sweep, rolling_beta, get_trades_df

st.title("Statistical Arbitrage Dashboard")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Configuration")
    ticker_choices = ["KO", "PEP", "AAPL", "MSFT", "JPM", "BAC"]
    tickers = st.multiselect("Choose stocks", options=ticker_choices, default=["KO", "PEP"])
    if len(tickers) < 2:
        st.warning("Select at least two stocks for pairs trading analysis.")
        st.stop()
    ticker1, ticker2 = tickers[0], tickers[1]

    entry = st.slider("Entry Threshold (abs z)", 0.01, 2.0, 1.0, 0.01)
    exit  = st.slider("Exit Threshold (abs z)",  0.0,  1.0, 0.5, 0.01)
    window = st.number_input("Rolling Window", value=60, step=1, min_value=10)
    commission = st.number_input("Commission per side (fraction)", value=0.001, step=0.0001)
    slippage  = st.number_input("Slippage per side (fraction)",  value=0.0002, step=0.0001)
    start_date = st.date_input("Start Date", value=date(2020, 1, 1))
    end_date   = st.date_input("End Date",   value=date(2025, 7, 31))

@st.cache_data(show_spinner=False)
def load_prices(tickers, start, end):
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    # Expect MultiIndex columns: ('Close', 'KO'), ...
    closes = df.xs('Close', axis=1, level=0).dropna()
    return closes

prices = load_prices([ticker1, ticker2], start_date, end_date)

# ---------------- Rolling beta/alpha & spread ----------------
X = prices[ticker2]
Y = prices[ticker1]

betas, alphas = rolling_beta(Y, X, window=window)  # your backend function
spread = (Y - (betas * X + alphas)).dropna()

# Rolling z-score on same window
mu = spread.rolling(window).mean()
sigma = spread.rolling(window).std().clip(lower=1e-8)
zscore = ((spread - mu) / sigma).dropna()

# ---------------- Positions (state machine) ----------------
def generate_positions(z, entry=1.0, exit=0.5):
    pos = pd.Series(0.0, index=z.index)
    state = 0
    for t, zt in z.items():
        if state == 0:
            if zt > entry:
                state = -1   # short spread (short Y, long X)
            elif zt < -entry:
                state = 1    # long spread (long Y, short X)
        elif state == 1:      # long
            if zt >= -exit:
                state = 0
        elif state == -1:     # short
            if zt <= exit:
                state = 0
        pos.loc[t] = state
    return pos

positions = generate_positions(zscore, entry=entry, exit=exit)

# ---------------- Returns & sizing ----------------
returns = prices.pct_change().reindex(zscore.index).dropna()
roll_beta = betas.reindex(returns.index).ffill()

# Spread leg return (Y - beta*X)
spread_ret = returns[ticker1] - roll_beta * returns[ticker2]

# Vol targeting
vol = spread_ret.rolling(window).std().clip(lower=1e-8)
target_vol = 0.10 / np.sqrt(252)  # 10% ann vol
leverage = (target_vol / vol).clip(upper=5.0)

pos_sized = (positions * leverage).shift(1).fillna(0)  # lag execution
gross_ret = (pos_sized * spread_ret).fillna(0)

# Costs per side on position change day
per_side_cost = commission + slippage
trade_sides = positions.diff().abs().clip(upper=2).reindex(gross_ret.index).fillna(0)
net_ret = gross_ret - (per_side_cost * trade_sides)

equity_gross = (1 + gross_ret).cumprod()
equity_net   = (1 + net_ret).cumprod()

# ---------------- Plots ----------------
fig = go.Figure()
fig.add_trace(go.Scatter(x=spread.index, y=spread, name='Spread'))
fig.add_trace(go.Scatter(x=zscore.index, y=zscore, name='Z-Score', yaxis='y2'))
fig.add_trace(go.Scatter(x=positions.index, y=positions, name='Signal', yaxis='y2', mode='lines'))
for y0, c, d in [(entry,'red','dash'), (-entry,'green','dash'), (exit,'orange','dot'), (-exit,'orange','dot')]:
    fig.add_shape(type='line', x0=spread.index.min(), x1=spread.index.max(), y0=y0, y1=y0,
                  line=dict(color=c, dash=d), yref='y2')
fig.update_layout(
    title="Spread, Z-Score, and Signals",
    xaxis=dict(title='Date'),
    yaxis=dict(title='Spread'),
    yaxis2=dict(title='Z-Score/Signal', overlaying='y', side='right'),
    legend=dict(orientation='h', x=0, y=1.075),
    hovermode="x unified",
    height=600
)
with st.expander("Show Spread, Z-Score, and Signals"):
    st.plotly_chart(fig, use_container_width=True)

for t in [ticker1, ticker2]:
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(x=prices.index, y=prices[t], mode='lines', name=f'{t} Price'))
    fig_price.update_layout(title=f'{t} End of Day Price', xaxis_title='Date', yaxis_title='Price', hovermode='x unified')
    st.plotly_chart(fig_price, use_container_width=True)

st.subheader("Cumulative P&L")
fig_pnl = go.Figure()
fig_pnl.add_trace(go.Scatter(x=equity_net.index, y=equity_net, mode='lines', name='After Costs'))
fig_pnl.add_trace(go.Scatter(x=equity_gross.index, y=equity_gross, mode='lines', name='Before Costs'))
fig_pnl.update_layout(title='Cumulative P&L', xaxis_title='Date', yaxis_title='Portfolio Value', hovermode='x unified')
st.plotly_chart(fig_pnl, use_container_width=True)

mean_daily = net_ret.mean()
std_daily  = net_ret.std()
sharpe = (mean_daily / std_daily * np.sqrt(252)) if std_daily > 0 else 0.0
st.markdown(f"**Annualized Sharpe (after costs):** {sharpe:.2f}")
st.markdown(f"**Annualized Vol (after costs):** {(std_daily*np.sqrt(252)):.2%}")

# Trades table (use rolling beta at trade time, not the static OLS beta)
trades_df = get_trades_df(positions, zscore, prices, ticker1, ticker2, roll_beta)
st.subheader("Trade Table")

if not trades_df.empty:
    st.dataframe(trades_df)
else:
    st.write("No trades to display.")

# Heatmap sweep (ensure parameter_sweep recomputes pnl internally for each (entry, exit))
st.subheader("Parameter Sweep: Sharpe Ratio Heatmap")
sweep_df = parameter_sweep(zscore, returns, ticker1, ticker2, roll_beta,
                           commission_per_trade=commission, slippage_per_trade=slippage)
pivot = sweep_df.pivot(index="entry", columns="exit", values="sharpe")
fig_hm = px.imshow(pivot, labels=dict(x="Exit Threshold", y="Entry Threshold", color="Sharpe Ratio"),
                   aspect="auto", text_auto=".2f", color_continuous_scale="RdYlGn")
fig_hm.update_layout(title="Sharpe Ratio Heatmap")
st.plotly_chart(fig_hm, use_container_width=True)
best = sweep_df.loc[sweep_df['sharpe'].idxmax()]
st.success(f"Best Sharpe: {best['sharpe']:.2f} at entry={best['entry']}, exit={best['exit']} ({int(best['num_trades'])} trades)")

