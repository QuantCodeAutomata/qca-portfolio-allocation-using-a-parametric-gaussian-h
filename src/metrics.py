"""Performance metrics and diagnostics module.

This module computes various performance metrics for portfolio evaluation.
"""

import numpy as np
import pandas as pd
from typing import Dict


def compute_cumulative_returns(returns: pd.Series) -> pd.Series:
    """Compute cumulative returns from daily returns.
    
    Args:
        returns: Series of daily returns
        
    Returns:
        Series of cumulative returns
    """
    return (1 + returns).cumprod() - 1


def compute_annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute annualized return.
    
    Args:
        returns: Series of daily returns
        periods_per_year: Number of trading periods per year
        
    Returns:
        Annualized return
    """
    total_return = (1 + returns).prod() - 1
    n_periods = len(returns)
    n_years = n_periods / periods_per_year
    
    if n_years > 0:
        annualized = (1 + total_return) ** (1 / n_years) - 1
    else:
        annualized = 0.0
    
    return annualized


def compute_annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Compute annualized volatility.
    
    Args:
        returns: Series of daily returns
        periods_per_year: Number of trading periods per year
        
    Returns:
        Annualized volatility
    """
    return returns.std() * np.sqrt(periods_per_year)


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """Compute Sharpe ratio.
    
    Args:
        returns: Series of daily returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of trading periods per year
        
    Returns:
        Sharpe ratio
    """
    excess_returns = returns - risk_free_rate / periods_per_year
    
    if excess_returns.std() > 0:
        sharpe = excess_returns.mean() / excess_returns.std() * np.sqrt(periods_per_year)
    else:
        sharpe = 0.0
    
    return sharpe


def compute_max_drawdown(returns: pd.Series) -> float:
    """Compute maximum drawdown.
    
    Args:
        returns: Series of daily returns
        
    Returns:
        Maximum drawdown (positive value)
    """
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_dd = drawdown.min()
    
    return abs(max_dd)


def compute_calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """Compute Calmar ratio (annualized return / max drawdown).
    
    Args:
        returns: Series of daily returns
        periods_per_year: Number of trading periods per year
        
    Returns:
        Calmar ratio
    """
    ann_return = compute_annualized_return(returns, periods_per_year)
    max_dd = compute_max_drawdown(returns)
    
    if max_dd > 0:
        calmar = ann_return / max_dd
    else:
        calmar = 0.0
    
    return calmar


def compute_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> float:
    """Compute Sortino ratio (uses downside deviation).
    
    Args:
        returns: Series of daily returns
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of trading periods per year
        
    Returns:
        Sortino ratio
    """
    excess_returns = returns - risk_free_rate / periods_per_year
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) > 0 and downside_returns.std() > 0:
        downside_std = downside_returns.std()
        sortino = excess_returns.mean() / downside_std * np.sqrt(periods_per_year)
    else:
        sortino = 0.0
    
    return sortino


def compute_win_rate(returns: pd.Series) -> float:
    """Compute win rate (fraction of positive returns).
    
    Args:
        returns: Series of daily returns
        
    Returns:
        Win rate (0 to 1)
    """
    if len(returns) > 0:
        return (returns > 0).sum() / len(returns)
    else:
        return 0.0


def compute_average_turnover(turnover: pd.Series) -> float:
    """Compute average turnover.
    
    Args:
        turnover: Series of daily turnover values
        
    Returns:
        Average turnover
    """
    return turnover.mean()


def compute_average_effective_positions(effective_positions: pd.Series) -> float:
    """Compute average effective number of positions.
    
    Args:
        effective_positions: Series of daily effective position counts
        
    Returns:
        Average effective positions
    """
    return effective_positions.mean()


def compute_all_metrics(results_df: pd.DataFrame, risk_free_rate: float = 0.0) -> Dict:
    """Compute all performance metrics.
    
    Args:
        results_df: DataFrame with backtest results
        risk_free_rate: Annual risk-free rate
        
    Returns:
        Dictionary of metrics
    """
    returns = results_df['portfolio_return']
    
    metrics = {
        'Total Return': (1 + returns).prod() - 1,
        'Annualized Return': compute_annualized_return(returns),
        'Annualized Volatility': compute_annualized_volatility(returns),
        'Sharpe Ratio': compute_sharpe_ratio(returns, risk_free_rate),
        'Sortino Ratio': compute_sortino_ratio(returns, risk_free_rate),
        'Max Drawdown': compute_max_drawdown(returns),
        'Calmar Ratio': compute_calmar_ratio(returns),
        'Win Rate': compute_win_rate(returns),
        'Average Turnover': compute_average_turnover(results_df['turnover']),
        'Average Effective Positions': compute_average_effective_positions(results_df['effective_positions']),
        'Number of Days': len(returns),
        'Average Daily Return': returns.mean(),
        'Daily Volatility': returns.std(),
        'Min Daily Return': returns.min(),
        'Max Daily Return': returns.max()
    }
    
    return metrics


def print_metrics(metrics: Dict):
    """Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
    """
    print("\n" + "="*60)
    print("PERFORMANCE METRICS")
    print("="*60)
    
    print(f"\nReturn Metrics:")
    print(f"  Total Return:              {metrics['Total Return']:>10.2%}")
    print(f"  Annualized Return:         {metrics['Annualized Return']:>10.2%}")
    print(f"  Average Daily Return:      {metrics['Average Daily Return']:>10.4%}")
    
    print(f"\nRisk Metrics:")
    print(f"  Annualized Volatility:     {metrics['Annualized Volatility']:>10.2%}")
    print(f"  Daily Volatility:          {metrics['Daily Volatility']:>10.4%}")
    print(f"  Max Drawdown:              {metrics['Max Drawdown']:>10.2%}")
    
    print(f"\nRisk-Adjusted Returns:")
    print(f"  Sharpe Ratio:              {metrics['Sharpe Ratio']:>10.2f}")
    print(f"  Sortino Ratio:             {metrics['Sortino Ratio']:>10.2f}")
    print(f"  Calmar Ratio:              {metrics['Calmar Ratio']:>10.2f}")
    
    print(f"\nTrading Metrics:")
    print(f"  Win Rate:                  {metrics['Win Rate']:>10.2%}")
    print(f"  Average Turnover:          {metrics['Average Turnover']:>10.4f}")
    print(f"  Avg Effective Positions:   {metrics['Average Effective Positions']:>10.2f}")
    
    print(f"\nDaily Return Range:")
    print(f"  Min Daily Return:          {metrics['Min Daily Return']:>10.4%}")
    print(f"  Max Daily Return:          {metrics['Max Daily Return']:>10.4%}")
    
    print(f"\nBacktest Period:")
    print(f"  Number of Days:            {metrics['Number of Days']:>10.0f}")
    
    print("="*60 + "\n")


def save_metrics_to_file(metrics: Dict, filepath: str):
    """Save metrics to markdown file.
    
    Args:
        metrics: Dictionary of metrics
        filepath: Path to save file
    """
    with open(filepath, 'w') as f:
        f.write("# Portfolio Allocation using Parametric Gaussian HMM - Results\n\n")
        f.write("## Performance Metrics\n\n")
        
        f.write("### Return Metrics\n\n")
        f.write(f"- **Total Return**: {metrics['Total Return']:.2%}\n")
        f.write(f"- **Annualized Return**: {metrics['Annualized Return']:.2%}\n")
        f.write(f"- **Average Daily Return**: {metrics['Average Daily Return']:.4%}\n\n")
        
        f.write("### Risk Metrics\n\n")
        f.write(f"- **Annualized Volatility**: {metrics['Annualized Volatility']:.2%}\n")
        f.write(f"- **Daily Volatility**: {metrics['Daily Volatility']:.4%}\n")
        f.write(f"- **Max Drawdown**: {metrics['Max Drawdown']:.2%}\n\n")
        
        f.write("### Risk-Adjusted Returns\n\n")
        f.write(f"- **Sharpe Ratio**: {metrics['Sharpe Ratio']:.2f}\n")
        f.write(f"- **Sortino Ratio**: {metrics['Sortino Ratio']:.2f}\n")
        f.write(f"- **Calmar Ratio**: {metrics['Calmar Ratio']:.2f}\n\n")
        
        f.write("### Trading Metrics\n\n")
        f.write(f"- **Win Rate**: {metrics['Win Rate']:.2%}\n")
        f.write(f"- **Average Turnover**: {metrics['Average Turnover']:.4f}\n")
        f.write(f"- **Average Effective Positions**: {metrics['Average Effective Positions']:.2f}\n\n")
        
        f.write("### Daily Return Range\n\n")
        f.write(f"- **Min Daily Return**: {metrics['Min Daily Return']:.4%}\n")
        f.write(f"- **Max Daily Return**: {metrics['Max Daily Return']:.4%}\n\n")
        
        f.write("### Backtest Period\n\n")
        f.write(f"- **Number of Days**: {metrics['Number of Days']:.0f}\n\n")
        
        f.write("## Methodology\n\n")
        f.write("This strategy uses a rolling Gaussian Hidden Markov Model (HMM) with:\n\n")
        f.write("1. **Dynamic Model Selection**: Periodic HMM order selection using penalized predictive log-likelihood\n")
        f.write("2. **Regime Template Tracking**: Novel mechanism using 2-Wasserstein distance and exponential smoothing\n")
        f.write("3. **Transaction-Cost-Aware MVO**: Daily rebalanced Mean-Variance Optimization with L1 transaction costs\n\n")
        f.write("The strategy is strictly causal, using only information available up to t-1 for decisions at time t.\n")
