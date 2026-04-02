# Portfolio Allocation using Parametric Gaussian HMM - Results

## Performance Metrics

### Return Metrics

- **Total Return**: 12.96%
- **Annualized Return**: 28.11%
- **Average Daily Return**: 0.0993%

### Risk Metrics

- **Annualized Volatility**: 6.99%
- **Daily Volatility**: 0.4404%
- **Max Drawdown**: 1.97%

### Risk-Adjusted Returns

- **Sharpe Ratio**: 3.58
- **Sortino Ratio**: 5.10
- **Calmar Ratio**: 14.29

### Trading Metrics

- **Win Rate**: 63.71%
- **Average Turnover**: 0.0089
- **Average Effective Positions**: 2.08

### Daily Return Range

- **Min Daily Return**: -1.4295%
- **Max Daily Return**: 1.4043%

### Backtest Period

- **Number of Days**: 124

## Methodology

This strategy uses a rolling Gaussian Hidden Markov Model (HMM) with:

1. **Dynamic Model Selection**: Periodic HMM order selection using penalized predictive log-likelihood
2. **Regime Template Tracking**: Novel mechanism using 2-Wasserstein distance and exponential smoothing
3. **Transaction-Cost-Aware MVO**: Daily rebalanced Mean-Variance Optimization with L1 transaction costs

The strategy is strictly causal, using only information available up to t-1 for decisions at time t.
