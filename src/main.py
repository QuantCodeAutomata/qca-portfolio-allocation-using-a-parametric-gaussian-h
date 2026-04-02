"""Main execution script for HMM-based portfolio allocation experiment."""

import yaml
import pandas as pd
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_and_prepare_data
from src.backtest_engine import HMMPortfolioBacktest
from src.metrics import compute_all_metrics, print_metrics, save_metrics_to_file
from src.visualization import create_all_plots


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main execution function."""
    print("="*80)
    print("Portfolio Allocation using Parametric Gaussian HMM")
    print("with Wasserstein Template Tracking")
    print("="*80)
    
    # Load configuration
    print("\nLoading configuration...")
    config = load_config("config.yaml")
    
    # Load and prepare data
    print("\nLoading and preparing data...")
    returns, features, prices, split_date = load_and_prepare_data(config)
    
    # Initialize backtest engine
    print("\nInitializing backtest engine...")
    backtest = HMMPortfolioBacktest(config)
    
    # Run backtest
    print("\nRunning backtest...")
    results_df = backtest.run_backtest(features, returns, split_date)
    
    # Compute metrics
    print("\nComputing performance metrics...")
    metrics = compute_all_metrics(results_df)
    print_metrics(metrics)
    
    # Save results
    print("\nSaving results...")
    os.makedirs("results", exist_ok=True)
    
    # Save results DataFrame
    results_df.to_csv("results/backtest_results.csv")
    print("Saved: results/backtest_results.csv")
    
    # Save metrics
    save_metrics_to_file(metrics, "results/RESULTS.md")
    print("Saved: results/RESULTS.md")
    
    # Create visualizations
    asset_names = list(config['data']['tickers'].keys())
    create_all_plots(results_df, asset_names, output_dir="results/plots")
    
    print("\n" + "="*80)
    print("Experiment completed successfully!")
    print("="*80)
    
    return results_df, metrics


if __name__ == "__main__":
    results_df, metrics = main()
