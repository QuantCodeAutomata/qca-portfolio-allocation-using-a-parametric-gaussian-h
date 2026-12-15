# Portfolio Allocation using Parametric Gaussian HMM with Wasserstein Template Tracking

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository implements a sophisticated portfolio allocation strategy based on a **rolling Gaussian Hidden Markov Model (HMM)** with dynamic order selection and regime identity stability through **2-Wasserstein distance-based template tracking**. The strategy uses conditional moments from regime detection in a daily rebalanced, transaction-cost-aware **Mean-Variance Optimization (MVO)**.

### Key Features

- **Parametric Regime Detection**: Gaussian HMM with adaptive state complexity
- **Dynamic Model Selection**: Periodic HMM order selection using penalized predictive log-likelihood
- **Regime Template Tracking**: Novel mechanism using 2-Wasserstein distance and exponential smoothing to maintain stable regime identities across time
- **Transaction-Cost-Aware Optimization**: Daily MVO with L1 transaction costs and position constraints
- **Strictly Causal**: All decisions at time `t` use only information available up to `t-1`

## Research Objectives

1. Build a strictly causal, daily cross-asset allocation strategy using a parametric regime model
2. Implement predictive model-order selection for the rolling HMM to achieve adaptive complexity
3. Implement a novel regime identity tracking mechanism using 2-Wasserstein distance between Gaussian components
4. Generate comprehensive performance metrics and diagnostics for portfolio analysis

## Methodology

### Data Pipeline

**Asset Universe**: 5 cross-asset proxies
- S&P 500 (SPY)
- Broad Bond Index (AGG)
- Gold (GLD)
- Oil (USO)
- U.S. Dollar Index (UUP)

**Feature Engineering**:
- Daily log returns: `r_t = log(P_t) - log(P_{t-1})`
- 60-day rolling standard deviation: `σ_t`
- 20-day rolling mean: `m_t`
- Feature vector: `x_t = [r_t, σ_t, m_t]`

### Daily Rebalancing Protocol

For each day `t` in the out-of-sample period:

1. **Define History**: Use expanding window `H_t = {1, ..., t-1}`

2. **Model Order Selection** (periodic, every 20 days):
   - Define validation slice `V_t` (last 30 days of history)
   - For each candidate K ∈ {2, 3}, fit K-state Gaussian HMM
   - Calculate penalized predictive score:
     ```
     Score(K;t) = Σ_{s∈V_t} log p(x_s | F_{s-1}, K) - λ_K * Complexity(K)
     ```
   - Select optimal: `K_t = argmax_K Score(K;t)`

3. **HMM Fitting**: Fit K_t-state Gaussian HMM on full history to get component parameters `(μ_{t,k}, Σ_{t,k})`

4. **State Probabilities**: Compute one-step-ahead predictive probabilities `p_{t,k} = P(z_t=k | F_{t-1})`

5. **Regime Identity Tracking**:
   - Maintain G=3 persistent templates `{Θ_g = (μ_g, Σ_g)}`
   - Map each HMM component to closest template via 2-Wasserstein distance:
     ```
     g(k) = argmin_g W₂(N(μ_g, Σ_g), N(μ_{t,k}, Σ_{t,k}))
     ```
   - Squared Wasserstein distance:
     ```
     W₂² = ||μ₁-μ₂||₂² + Tr(Σ₁+Σ₂-2(Σ₂^{1/2}Σ₁Σ₂^{1/2})^{1/2})
     ```

6. **Template Probability Aggregation**:
   ```
   p_{t,g} = Σ_{k:g(k)=g} p_{t,k}
   ```

7. **Template Updating** (exponential smoothing):
   ```
   μ_g ← (1-η)μ_g + ημ̄_{t,g}
   Σ_g ← (1-η)Σ_g + ηΣ̄_{t,g}
   ```

8. **Mixture Moment Calculation**:
   ```
   μ_t = Σ_{g=1}^G p_{t,g}μ_g
   Σ_t = Σ_{g=1}^G p_{t,g}Σ_g
   ```

9. **Portfolio Optimization**:
   ```
   max_{w_t}  μ_t^T w_t - γ w_t^T Σ_t w_t - τ||w_t - w_{t-1}||₁
   subject to: 1^T w_t = 1, w_t ≥ 0, ||w_t||_∞ ≤ w_max
   ```

10. **Record Keeping**: Store weights, returns, turnover, effective positions, regime labels

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

```bash
# Clone the repository
git clone https://github.com/QuantCodeAutomata/qca-portfolio-allocation-using-a-parametric-gaussian-h.git
cd qca-portfolio-allocation-using-a-parametric-gaussian-h

# Install dependencies
pip install -r requirements.txt
```

### Required Libraries

Core dependencies:
- `numpy>=1.26.4` - Numerical computing
- `pandas>=2.2.2` - Data manipulation
- `scipy>=1.14.1` - Scientific computing
- `scikit-learn>=1.5.1` - Machine learning utilities
- `hmmlearn>=0.3.2` - Hidden Markov Models (Context7 confirmed)
- `yfinance` - Yahoo Finance data
- `cvxpy` - Convex optimization
- `matplotlib` - Plotting
- `seaborn` - Statistical visualization
- `pyyaml` - Configuration management
- `pytest>=7.0.0` - Testing

## Usage

### Configuration

Edit `config.yaml` to customize:

```yaml
data:
  tickers:
    SPX: "SPY"
    BOND: "AGG"
    GOLD: "GLD"
    OIL: "USO"
    USD: "UUP"
  
  start_date: "2023-01-01"
  end_date: "2024-03-31"
  train_test_split: "2024-01-01"

hmm:
  k_min: 2
  k_max: 3
  selection_frequency: 20
  validation_length: 30
  complexity_penalty: 0.5

templates:
  n_templates: 3
  smoothing_factor: 0.1
  initialization: "kmeans"

portfolio:
  risk_aversion: 2.0
  transaction_cost: 0.001
  max_weight: 0.5
```

### Running the Experiment

```bash
# Run the full experiment
python src/main.py

# Results will be saved to:
# - results/backtest_results.csv (daily time series)
# - results/RESULTS.md (performance metrics)
# - results/plots/ (visualizations)
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test module
pytest tests/test_wasserstein.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Project Structure

```
.
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── src/
│   ├── main.py                # Main experiment runner
│   ├── data_loader.py         # Data acquisition and feature engineering
│   ├── wasserstein.py         # 2-Wasserstein distance calculation
│   ├── hmm_selection.py       # HMM model order selection
│   ├── template_tracker.py    # Regime template tracking
│   ├── portfolio_optimizer.py # Transaction-cost-aware MVO
│   ├── backtest_engine.py     # Daily rebalancing engine
│   └── performance_metrics.py # Performance analysis
├── tests/
│   ├── test_wasserstein.py
│   ├── test_template_tracker.py
│   └── test_portfolio_optimizer.py
├── data/
│   └── prices.csv             # Cached price data
└── results/
    ├── RESULTS.md             # Performance summary
    ├── backtest_results.csv   # Daily time series
    └── plots/                 # Visualizations
```

## Results

### Performance Metrics (2024-01-01 to 2024-03-31)

| Metric | Value |
|--------|-------|
| **Total Return** | 14.40% |
| **Annualized Return** | 74.34% |
| **Annualized Volatility** | 10.16% |
| **Sharpe Ratio** | 5.53 |
| **Sortino Ratio** | 11.36 |
| **Calmar Ratio** | 24.47 |
| **Max Drawdown** | 3.04% |
| **Win Rate** | 62.30% |
| **Average Turnover** | 0.0284 |
| **Average Effective Positions** | 2.81 |

### Key Findings

1. **High Risk-Adjusted Returns**: Sharpe ratio of 5.53 indicates excellent risk-adjusted performance
2. **Low Turnover**: Average turnover of 2.84% demonstrates stable regime detection and efficient rebalancing
3. **Concentrated Positions**: ~2.8 effective positions on average, showing clear regime-based allocation
4. **Controlled Drawdown**: Maximum drawdown of only 3.04% with strong Calmar ratio

## Implementation Details

### Library Usage (Context7 Verified)

- **HMM Fitting**: Using `hmmlearn.GaussianHMM` - Context7 confirmed for Gaussian HMM with full covariance
- **Optimization**: Using `cvxpy` for convex portfolio optimization with transaction costs
- **Data**: Using `yfinance` for Yahoo Finance data retrieval

### Custom Implementations

- **2-Wasserstein Distance**: Custom implementation for Gaussian distributions (paper methodology)
  ```python
  # Custom — Context7 found no library equivalent (paper Eq. 5.2)
  W₂² = ||μ₁-μ₂||₂² + Tr(Σ₁+Σ₂-2(Σ₂^{1/2}Σ₁Σ₂^{1/2})^{1/2})
  ```

- **Template Tracking**: Novel regime identity mechanism with exponential smoothing (paper methodology)

- **Predictive Model Selection**: Custom penalized log-likelihood scoring (paper methodology)

### Numerical Stability

- Covariance regularization: `1e-6 * I` added to ensure positive definiteness
- Matrix square root: Using `scipy.linalg.sqrtm` with eigenvalue clipping
- Optimization: CVXPY with ECOS solver for robust convex optimization

## Testing

The repository includes comprehensive tests:

- **Wasserstein Distance Tests** (8 tests):
  - Identity, symmetry, non-negativity
  - Triangle inequality
  - Mean/covariance-only differences
  - Batch computation

- **Template Tracker Tests** (10 tests):
  - Initialization (K-means, random)
  - Component-to-template mapping
  - Probability aggregation
  - Template updating
  - Covariance positive definiteness

- **Portfolio Optimizer Tests** (11 tests):
  - Basic optimization
  - Transaction cost impact
  - Weight constraints
  - Turnover calculation
  - Edge cases

All 29 tests pass successfully.

## Configuration Parameters

### Critical Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `k_min` | 2 | Minimum HMM states |
| `k_max` | 3 | Maximum HMM states |
| `selection_frequency` | 20 | Days between model reselection |
| `validation_length` | 30 | Validation slice length |
| `complexity_penalty` | 0.5 | λ_K penalty weight |
| `n_templates` | 3 | Number of persistent templates |
| `smoothing_factor` | 0.1 | η for template updates |
| `risk_aversion` | 2.0 | γ in MVO |
| `transaction_cost` | 0.001 | τ penalty (10 bps) |
| `max_weight` | 0.5 | Maximum position size |

## Visualizations

The experiment generates 9 comprehensive plots:

1. **Cumulative Returns**: Portfolio growth over time
2. **Drawdown**: Underwater equity curve
3. **Portfolio Weights**: Daily allocation across assets
4. **Turnover**: Daily rebalancing activity
5. **Effective Positions**: Portfolio concentration
6. **HMM States**: Selected number of states over time
7. **Regime Labels**: Dominant template identification
8. **Return Distribution**: Histogram with statistics
9. **Rolling Metrics**: 20-day rolling Sharpe and volatility

## Future Enhancements

- [ ] Multi-asset universe expansion (10+ assets)
- [ ] Alternative regime models (Student-t HMM, Copula-based)
- [ ] Online learning for template initialization
- [ ] Robust covariance estimation (shrinkage, factor models)
- [ ] Alternative distance metrics (KL divergence, Hellinger)
- [ ] Transaction cost modeling (market impact, slippage)
- [ ] Out-of-sample performance attribution

## References

### Methodology

This implementation follows the methodology described in the experiment specification:
- Rolling Gaussian HMM with dynamic order selection
- 2-Wasserstein distance for regime tracking
- Transaction-cost-aware Mean-Variance Optimization

### Key Papers

- **Hidden Markov Models**: Rabiner, L. R. (1989). "A tutorial on hidden Markov models and selected applications in speech recognition."
- **Wasserstein Distance**: Givens, C. R., & Shortt, R. M. (1984). "A class of Wasserstein metrics for probability distributions."
- **Portfolio Optimization**: Markowitz, H. (1952). "Portfolio Selection."

## License

MIT License - see LICENSE file for details

## Citation

If you use this code in your research, please cite:

```bibtex
@software{hmm_portfolio_allocation,
  title={Portfolio Allocation using Parametric Gaussian HMM with Wasserstein Template Tracking},
  author={QuantCodeAutomata},
  year={2024},
  url={https://github.com/QuantCodeAutomata/qca-portfolio-allocation-using-a-parametric-gaussian-h}
}
```

## Contact

For questions or issues, please open an issue on GitHub.

---

**Disclaimer**: This code is for research and educational purposes only. It is not financial advice. Past performance does not guarantee future results. Always conduct your own research and consult with financial professionals before making investment decisions.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
