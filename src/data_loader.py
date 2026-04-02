"""Data acquisition and feature engineering module.

This module handles downloading price data from Yahoo Finance and computing
the feature vector x_t = [r_t, σ_t, m_t] as specified in the methodology.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Dict, Tuple
import os


def download_data(
    tickers: Dict[str, str],
    start_date: str,
    end_date: str,
    cache_dir: str = "data"
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance.
    
    Args:
        tickers: Dictionary mapping asset names to Yahoo Finance tickers
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        cache_dir: Directory to cache downloaded data
        
    Returns:
        DataFrame with adjusted close prices, indexed by date
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "prices.csv")
    
    # Try to load from cache
    if os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}")
        prices = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        return prices
    
    print(f"Downloading data from Yahoo Finance...")
    prices_dict = {}
    
    for asset_name, ticker in tickers.items():
        print(f"  Downloading {asset_name} ({ticker})...")
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)
            if len(data) == 0:
                print(f"  Warning: No data for {asset_name}")
                continue
            
            # Handle MultiIndex columns from yfinance
            if isinstance(data.columns, pd.MultiIndex):
                # Get the Close price column
                if ('Close', ticker) in data.columns:
                    prices_dict[asset_name] = data[('Close', ticker)]
                elif 'Close' in data.columns.get_level_values(0):
                    prices_dict[asset_name] = data['Close'].iloc[:, 0]
                else:
                    print(f"  Warning: No price data for {asset_name}")
                    continue
            else:
                # Single ticker download
                if 'Adj Close' in data.columns:
                    prices_dict[asset_name] = data['Adj Close']
                elif 'Close' in data.columns:
                    prices_dict[asset_name] = data['Close']
                else:
                    print(f"  Warning: No price data for {asset_name}")
                    continue
        except Exception as e:
            print(f"  Error downloading {asset_name}: {e}")
            continue
    
    if len(prices_dict) == 0:
        raise ValueError("No data downloaded for any ticker")
    
    prices = pd.DataFrame(prices_dict)
    prices = prices.dropna()  # Remove days with missing data
    
    # Cache the data
    prices.to_csv(cache_file)
    print(f"Data cached to {cache_file}")
    
    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns: r_t = log(P_t) - log(P_{t-1}).
    
    Args:
        prices: DataFrame of adjusted close prices
        
    Returns:
        DataFrame of log returns
    """
    log_prices = np.log(prices)
    returns = log_prices.diff()
    return returns.dropna()


def compute_rolling_std(
    returns: pd.DataFrame,
    window: int = 60
) -> pd.DataFrame:
    """Compute rolling standard deviation: σ_t.
    
    Args:
        returns: DataFrame of log returns
        window: Rolling window size in days
        
    Returns:
        DataFrame of rolling standard deviations
    """
    rolling_std = returns.rolling(window=window, min_periods=window).std()
    return rolling_std


def compute_rolling_mean(
    returns: pd.DataFrame,
    window: int = 20
) -> pd.DataFrame:
    """Compute rolling mean: m_t.
    
    Args:
        returns: DataFrame of log returns
        window: Rolling window size in days
        
    Returns:
        DataFrame of rolling means
    """
    rolling_mean = returns.rolling(window=window, min_periods=window).mean()
    return rolling_mean


def construct_features(
    returns: pd.DataFrame,
    rolling_std_window: int = 60,
    rolling_mean_window: int = 20
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construct feature vector x_t = [r_t, σ_t, m_t] for each asset.
    
    As specified in the methodology, the feature vector consists of:
    - r_t: daily log returns
    - σ_t: 60-day rolling standard deviation
    - m_t: 20-day rolling mean
    
    Args:
        returns: DataFrame of log returns
        rolling_std_window: Window for rolling standard deviation
        rolling_mean_window: Window for rolling mean
        
    Returns:
        Tuple of (returns, rolling_std, rolling_mean, features)
        where features is a DataFrame with columns [asset_r, asset_std, asset_mean]
    """
    # Compute rolling statistics
    rolling_std = compute_rolling_std(returns, window=rolling_std_window)
    rolling_mean = compute_rolling_mean(returns, window=rolling_mean_window)
    
    # Align all data (remove NaN rows)
    aligned_data = pd.concat([returns, rolling_std, rolling_mean], axis=1, keys=['returns', 'std', 'mean'])
    aligned_data = aligned_data.dropna()
    
    # Extract aligned components
    returns_aligned = aligned_data['returns']
    std_aligned = aligned_data['std']
    mean_aligned = aligned_data['mean']
    
    # Construct feature matrix
    # For each asset, we have [r_t, σ_t, m_t]
    feature_list = []
    feature_names = []
    
    for asset in returns.columns:
        feature_list.extend([
            returns_aligned[asset],
            std_aligned[asset],
            mean_aligned[asset]
        ])
        feature_names.extend([
            f"{asset}_return",
            f"{asset}_std",
            f"{asset}_mean"
        ])
    
    features = pd.concat(feature_list, axis=1, keys=feature_names)
    
    return returns_aligned, std_aligned, mean_aligned, features


def load_and_prepare_data(config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load data and prepare features according to configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (returns, features, prices, train_test_split_date)
    """
    # Download prices
    prices = download_data(
        tickers=config['data']['tickers'],
        start_date=config['data']['start_date'],
        end_date=config['data']['end_date'],
        cache_dir="data"
    )
    
    # Compute log returns
    returns = compute_log_returns(prices)
    
    # Construct features
    returns_aligned, rolling_std, rolling_mean, features = construct_features(
        returns,
        rolling_std_window=config['data']['rolling_std_window'],
        rolling_mean_window=config['data']['rolling_mean_window']
    )
    
    # Get train/test split date
    split_date = config['data']['train_test_split']
    
    print(f"\nData Summary:")
    print(f"  Total days: {len(features)}")
    print(f"  Date range: {features.index[0]} to {features.index[-1]}")
    print(f"  Train/test split: {split_date}")
    print(f"  Assets: {list(config['data']['tickers'].keys())}")
    print(f"  Feature dimensions: {features.shape[1]} (3 per asset)")
    
    return returns_aligned, features, prices, split_date
