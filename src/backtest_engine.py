"""Main backtesting engine for HMM-based portfolio allocation.

This module implements the rolling daily rebalancing protocol as specified
in the methodology.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from src.hmm_selection import fit_hmm, get_hmm_parameters, predict_state_probabilities, select_model_order
from src.template_tracker import TemplateTracker
from src.portfolio_optimizer import (
    optimize_portfolio_from_mixture,
    compute_portfolio_return,
    compute_turnover,
    compute_effective_positions
)


class HMMPortfolioBacktest:
    """Backtesting engine for HMM-based portfolio allocation strategy."""
    
    def __init__(self, config: Dict):
        """Initialize backtest engine.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.n_assets = len(config['data']['tickers'])
        self.n_features = self.n_assets * 3  # [r, std, mean] per asset
        
        # Initialize template tracker
        self.template_tracker = TemplateTracker(
            n_templates=config['templates']['n_templates'],
            n_features=self.n_features,
            smoothing_factor=config['templates']['smoothing_factor'],
            regularization=config['templates']['regularization'],
            init_method=config['templates']['init_method']
        )
        
        # Track current state
        self.current_K = None
        self.last_selection_day = None
        
        # Results storage
        self.results = {
            'dates': [],
            'weights': [],
            'returns': [],
            'portfolio_returns': [],
            'turnover': [],
            'effective_positions': [],
            'n_states': [],
            'dominant_template': [],
            'template_probs': [],
            'mixture_means': [],
            'mixture_covs': []
        }
    
    def initialize_templates(self, X_init: np.ndarray):
        """Initialize templates from initial training data.
        
        Args:
            X_init: Initial feature matrix
        """
        self.template_tracker.initialize(X_init)
    
    def should_select_model_order(self, day_index: int) -> bool:
        """Determine if model order selection should be performed.
        
        Args:
            day_index: Current day index in out-of-sample period
            
        Returns:
            True if selection should be performed
        """
        if self.last_selection_day is None:
            return True
        
        days_since_selection = day_index - self.last_selection_day
        return days_since_selection >= self.config['hmm']['selection_frequency']
    
    def run_backtest(
        self,
        features: pd.DataFrame,
        returns: pd.DataFrame,
        split_date: str
    ) -> pd.DataFrame:
        """Run the full backtesting protocol.
        
        Args:
            features: Feature matrix (dates, n_features)
            returns: Return matrix (dates, n_assets)
            split_date: Train/test split date
            
        Returns:
            DataFrame with backtest results
        """
        # Split data
        train_features = features[features.index < split_date]
        test_features = features[features.index >= split_date]
        test_returns = returns[returns.index >= split_date]
        
        print(f"\nBacktest Configuration:")
        print(f"  Training period: {train_features.index[0]} to {train_features.index[-1]}")
        print(f"  Testing period: {test_features.index[0]} to {test_features.index[-1]}")
        print(f"  Training days: {len(train_features)}")
        print(f"  Testing days: {len(test_features)}")
        
        # Initialize templates from training data
        print(f"\nInitializing {self.config['templates']['n_templates']} templates...")
        self.initialize_templates(train_features.values)
        
        # Initialize weights
        if self.config['backtest']['initial_weights'] == "equal":
            previous_weights = np.ones(self.n_assets) / self.n_assets
        else:
            previous_weights = np.array(self.config['backtest']['initial_weights'])
        
        print(f"\nStarting daily rebalancing...")
        
        # Iterate through out-of-sample period
        import time
        start_time = time.time()
        for t_idx, date in enumerate(test_features.index):
            if t_idx % 20 == 0:
                elapsed = time.time() - start_time
                rate = (t_idx + 1) / elapsed if elapsed > 0 else 0
                eta = (len(test_features) - t_idx - 1) / rate if rate > 0 else 0
                print(f"  Day {t_idx+1}/{len(test_features)}: {date.date()} | {rate:.2f} days/sec | ETA: {eta/60:.1f} min")
            
            # Step 1: Define history H_t (expanding window)
            # History includes all training data plus test data up to t-1
            history_end_idx = train_features.index.get_loc(date) if date in train_features.index else len(train_features)
            
            # Get all data up to t-1
            if t_idx == 0:
                X_history = train_features.values
            else:
                X_history = pd.concat([
                    train_features,
                    test_features.iloc[:t_idx]
                ]).values
            
            # Step 2: Model Order Selection (periodic)
            if self.should_select_model_order(t_idx):
                self.current_K, scores, complexities = select_model_order(
                    X_history,
                    k_min=self.config['hmm']['k_min'],
                    k_max=self.config['hmm']['k_max'],
                    validation_length=self.config['hmm']['validation_length'],
                    complexity_penalty=self.config['hmm']['complexity_penalty'],
                    complexity_type=self.config['hmm']['complexity_type'],
                    hmm_config={
                        'covariance_type': self.config['hmm']['covariance_type'],
                        'n_iter': self.config['hmm']['n_iter'],
                        'tol': self.config['hmm']['tol'],
                        'random_state': self.config['hmm']['random_state'],
                        'n_init': self.config['hmm']['n_init']
                    }
                )
                self.last_selection_day = t_idx
            
            # Step 3: HMM Fitting
            model = fit_hmm(
                X_history,
                n_components=self.current_K,
                covariance_type=self.config['hmm']['covariance_type'],
                n_iter=self.config['hmm']['n_iter'],
                tol=self.config['hmm']['tol'],
                random_state=self.config['hmm']['random_state'],
                n_init=self.config['hmm']['n_init']
            )
            
            # Step 4: Extract HMM parameters
            component_means, component_covs = get_hmm_parameters(model)
            
            # Step 5: State Probabilities
            # Get one-step-ahead predictive probabilities for current day
            X_current = test_features.iloc[t_idx:t_idx+1].values
            state_probs = predict_state_probabilities(model, X_current)
            component_probs = state_probs[-1]  # Probabilities for current day
            
            # Step 6-8: Template Tracking and Mixture Moments
            template_output = self.template_tracker.process_hmm_output(
                component_means,
                component_covs,
                component_probs
            )
            
            mixture_mean = template_output['mixture_mean']
            mixture_cov = template_output['mixture_cov']
            template_probs = template_output['template_probs']
            dominant_template = template_output['dominant_template']
            
            # Step 9: Portfolio Optimization
            optimal_weights = optimize_portfolio_from_mixture(
                mixture_mean,
                mixture_cov,
                self.n_assets,
                previous_weights,
                risk_aversion=self.config['portfolio']['risk_aversion'],
                transaction_cost=self.config['portfolio']['transaction_cost'],
                max_weight=self.config['portfolio']['max_weight'],
                min_weight=self.config['portfolio']['min_weight']
            )
            
            # Step 10: Compute realized return
            realized_returns = test_returns.iloc[t_idx].values
            portfolio_return = compute_portfolio_return(optimal_weights, realized_returns)
            
            # Compute diagnostics
            turnover = compute_turnover(optimal_weights, previous_weights)
            n_eff = compute_effective_positions(optimal_weights)
            
            # Store results
            self.results['dates'].append(date)
            self.results['weights'].append(optimal_weights.copy())
            self.results['returns'].append(realized_returns.copy())
            self.results['portfolio_returns'].append(portfolio_return)
            self.results['turnover'].append(turnover)
            self.results['effective_positions'].append(n_eff)
            self.results['n_states'].append(self.current_K)
            self.results['dominant_template'].append(dominant_template)
            self.results['template_probs'].append(template_probs.copy())
            self.results['mixture_means'].append(mixture_mean.copy())
            self.results['mixture_covs'].append(mixture_cov.copy())
            
            # Update previous weights
            previous_weights = optimal_weights
        
        print(f"\nBacktest completed!")
        
        # Convert results to DataFrame
        results_df = self.create_results_dataframe()
        
        return results_df
    
    def create_results_dataframe(self) -> pd.DataFrame:
        """Create DataFrame from backtest results.
        
        Returns:
            DataFrame with all results
        """
        # Create main results DataFrame
        df = pd.DataFrame({
            'date': self.results['dates'],
            'portfolio_return': self.results['portfolio_returns'],
            'turnover': self.results['turnover'],
            'effective_positions': self.results['effective_positions'],
            'n_states': self.results['n_states'],
            'dominant_template': self.results['dominant_template']
        })
        df.set_index('date', inplace=True)
        
        # Add weights as separate columns
        weights_df = pd.DataFrame(
            self.results['weights'],
            index=df.index,
            columns=[f'weight_{i}' for i in range(self.n_assets)]
        )
        
        # Add template probabilities
        template_probs_df = pd.DataFrame(
            self.results['template_probs'],
            index=df.index,
            columns=[f'template_prob_{i}' for i in range(self.config['templates']['n_templates'])]
        )
        
        # Combine
        results_df = pd.concat([df, weights_df, template_probs_df], axis=1)
        
        return results_df
