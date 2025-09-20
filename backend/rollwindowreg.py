import pandas as pd
import numpy as np
import statsmodels.api as sm

def rolling_beta(Y, X, window=60):
    betas = pd.Series(index=Y.index, dtype=float)
    alphas = pd.Series(index=Y.index, dtype=float)
    for i in range(window, len(Y)):
        Y_win = Y.iloc[i-window:i]
        X_win = X.iloc[i-window:i]
        X_win_const = sm.add_constant(X_win)
        reg = sm.OLS(Y_win, X_win_const).fit()
        betas.iloc[i] = reg.params[1]    # X column
        alphas.iloc[i] = reg.params[0]   # intercept
    return betas, alphas