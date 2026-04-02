"""Visualization module for portfolio backtest results.

Using matplotlib and seaborn for plotting.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def plot_cumulative_returns(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot cumulative returns over time.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    cumulative_returns = (1 + results_df['portfolio_return']).cumprod() - 1
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(cumulative_returns.index, cumulative_returns.values, linewidth=2, label='Portfolio')
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Return')
    ax.set_title('Portfolio Cumulative Returns')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_drawdown(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot drawdown over time.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    cumulative = (1 + results_df['portfolio_return']).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
    ax.plot(drawdown.index, drawdown.values, linewidth=1, color='red')
    ax.set_xlabel('Date')
    ax.set_ylabel('Drawdown')
    ax.set_title('Portfolio Drawdown')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_portfolio_weights(
    results_df: pd.DataFrame,
    asset_names: List[str],
    save_path: str = None
):
    """Plot portfolio weights over time.
    
    Args:
        results_df: DataFrame with backtest results
        asset_names: List of asset names
        save_path: Path to save figure
    """
    weight_cols = [col for col in results_df.columns if col.startswith('weight_')]
    weights = results_df[weight_cols].values
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.stackplot(
        results_df.index,
        weights.T,
        labels=asset_names,
        alpha=0.7
    )
    ax.set_xlabel('Date')
    ax.set_ylabel('Portfolio Weight')
    ax.set_title('Portfolio Weights Over Time')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_turnover(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot turnover over time.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(results_df.index, results_df['turnover'].values, linewidth=1, alpha=0.7)
    ax.axhline(y=results_df['turnover'].mean(), color='red', linestyle='--', 
               label=f"Mean: {results_df['turnover'].mean():.4f}")
    ax.set_xlabel('Date')
    ax.set_ylabel('Turnover')
    ax.set_title('Portfolio Turnover Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_effective_positions(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot effective number of positions over time.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(results_df.index, results_df['effective_positions'].values, linewidth=1, alpha=0.7)
    ax.axhline(y=results_df['effective_positions'].mean(), color='red', linestyle='--',
               label=f"Mean: {results_df['effective_positions'].mean():.2f}")
    ax.set_xlabel('Date')
    ax.set_ylabel('Effective Number of Positions')
    ax.set_title('Effective Positions Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_regime_labels(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot dominant regime labels over time.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create color map for regimes
    n_regimes = results_df['dominant_template'].nunique()
    colors = plt.cm.Set3(np.linspace(0, 1, n_regimes))
    
    # Plot as step function
    for i, regime in enumerate(sorted(results_df['dominant_template'].unique())):
        mask = results_df['dominant_template'] == regime
        ax.scatter(
            results_df.index[mask],
            results_df['dominant_template'][mask],
            c=[colors[i]],
            label=f'Regime {regime}',
            alpha=0.6,
            s=10
        )
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Dominant Regime')
    ax.set_title('Dominant Regime Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_hmm_states(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot number of HMM states over time.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(results_df.index, results_df['n_states'].values, linewidth=2, marker='o', markersize=3)
    ax.set_xlabel('Date')
    ax.set_ylabel('Number of HMM States (K)')
    ax.set_title('Selected Number of HMM States Over Time')
    ax.set_yticks(sorted(results_df['n_states'].unique()))
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_return_distribution(
    results_df: pd.DataFrame,
    save_path: str = None
):
    """Plot distribution of daily returns.
    
    Args:
        results_df: DataFrame with backtest results
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1.hist(results_df['portfolio_return'].values, bins=50, alpha=0.7, edgecolor='black')
    ax1.axvline(x=results_df['portfolio_return'].mean(), color='red', linestyle='--',
                label=f"Mean: {results_df['portfolio_return'].mean():.4f}")
    ax1.set_xlabel('Daily Return')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Daily Returns')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(results_df['portfolio_return'].values, dist="norm", plot=ax2)
    ax2.set_title('Q-Q Plot (Normal Distribution)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def plot_rolling_metrics(
    results_df: pd.DataFrame,
    window: int = 60,
    save_path: str = None
):
    """Plot rolling performance metrics.
    
    Args:
        results_df: DataFrame with backtest results
        window: Rolling window size
        save_path: Path to save figure
    """
    returns = results_df['portfolio_return']
    
    rolling_mean = returns.rolling(window=window).mean() * 252
    rolling_std = returns.rolling(window=window).std() * np.sqrt(252)
    rolling_sharpe = rolling_mean / rolling_std
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Rolling return
    axes[0].plot(rolling_mean.index, rolling_mean.values, linewidth=2)
    axes[0].set_ylabel('Annualized Return')
    axes[0].set_title(f'{window}-Day Rolling Annualized Return')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='black', linestyle='--', alpha=0.3)
    
    # Rolling volatility
    axes[1].plot(rolling_std.index, rolling_std.values, linewidth=2, color='orange')
    axes[1].set_ylabel('Annualized Volatility')
    axes[1].set_title(f'{window}-Day Rolling Annualized Volatility')
    axes[1].grid(True, alpha=0.3)
    
    # Rolling Sharpe
    axes[2].plot(rolling_sharpe.index, rolling_sharpe.values, linewidth=2, color='green')
    axes[2].set_xlabel('Date')
    axes[2].set_ylabel('Sharpe Ratio')
    axes[2].set_title(f'{window}-Day Rolling Sharpe Ratio')
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.close()


def create_all_plots(
    results_df: pd.DataFrame,
    asset_names: List[str],
    output_dir: str = "results/plots"
):
    """Create all visualization plots.
    
    Args:
        results_df: DataFrame with backtest results
        asset_names: List of asset names
        output_dir: Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nGenerating visualizations...")
    
    plot_cumulative_returns(
        results_df,
        save_path=os.path.join(output_dir, "cumulative_returns.png")
    )
    
    plot_drawdown(
        results_df,
        save_path=os.path.join(output_dir, "drawdown.png")
    )
    
    plot_portfolio_weights(
        results_df,
        asset_names,
        save_path=os.path.join(output_dir, "portfolio_weights.png")
    )
    
    plot_turnover(
        results_df,
        save_path=os.path.join(output_dir, "turnover.png")
    )
    
    plot_effective_positions(
        results_df,
        save_path=os.path.join(output_dir, "effective_positions.png")
    )
    
    plot_regime_labels(
        results_df,
        save_path=os.path.join(output_dir, "regime_labels.png")
    )
    
    plot_hmm_states(
        results_df,
        save_path=os.path.join(output_dir, "hmm_states.png")
    )
    
    plot_return_distribution(
        results_df,
        save_path=os.path.join(output_dir, "return_distribution.png")
    )
    
    plot_rolling_metrics(
        results_df,
        window=60,
        save_path=os.path.join(output_dir, "rolling_metrics.png")
    )
    
    print(f"All plots saved to {output_dir}/")
