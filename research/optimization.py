"""
Parameter Optimization Module
Genetic Algorithm and Grid Search for Strategy Optimization
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
from loguru import logger
from itertools import product
import random


@dataclass
class OptimizationResult:
    """Result from optimization run"""
    best_params: Dict[str, Any]
    best_score: float
    all_results: List[Dict]
    convergence: List[float]


class GeneticOptimizer:
    """
    Genetic Algorithm for parameter optimization.

    Advantages over grid search:
    - Faster convergence
    - Can escape local optima
    - Works with continuous parameters
    """

    def __init__(
        self,
        objective_func: Callable,
        param_bounds: Dict[str, Tuple[float, float]],
        population_size: int = 50,
        generations: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.7,
        elite_ratio: float = 0.1,
        verbose: bool = True
    ):
        """
        Initialize genetic optimizer.

        Args:
            objective_func: Function that takes params dict and returns score
            param_bounds: Dict of parameter names to (min, max) tuples
            population_size: Size of population
            generations: Number of generations
            mutation_rate: Probability of mutation
            crossover_rate: Probability of crossover
            elite_ratio: Top performers to keep unchanged
            verbose: Print progress
        """
        self.objective_func = objective_func
        self.param_bounds = param_bounds
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_ratio = elite_ratio
        self.verbose = verbose

        self.param_names = list(param_bounds.keys())
        self.elite_count = int(population_size * elite_ratio)

    def _create_individual(self) -> Dict[str, float]:
        """Create random individual"""
        return {
            name: random.uniform(bounds[0], bounds[1])
            for name, bounds in self.param_bounds.items()
        }

    def _create_population(self) -> List[Dict[str, float]]:
        """Create initial population"""
        return [self._create_individual() for _ in range(self.population_size)]

    def _mutate(self, individual: Dict[str, float]) -> Dict[str, float]:
        """Mutate individual"""
        mutated = individual.copy()

        for name in self.param_names:
            if random.random() < self.mutation_rate:
                min_val, max_val = self.param_bounds[name]
                # Gaussian mutation
                std = (max_val - min_val) * 0.1
                mutated[name] = mutated[name] + random.gauss(0, std)
                # Clip to bounds
                mutated[name] = max(min_val, min(max_val, mutated[name]))

        return mutated

    def _crossover(
        self,
        parent1: Dict[str, float],
        parent2: Dict[str, float]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Crossover two parents"""
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()

        child1 = {}
        child2 = {}

        for name in self.param_names:
            if random.random() < 0.5:
                child1[name] = parent1[name]
                child2[name] = parent2[name]
            else:
                child1[name] = parent2[name]
                child2[name] = parent1[name]

        return child1, child2

    def _select_parents(
        self,
        population: List[Dict[str, float]],
        scores: List[float]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Tournament selection"""
        # Select tournament size
        k = max(2, len(population) // 10)

        # Tournament 1
        indices1 = random.sample(range(len(population)), k)
        best1_idx = max(indices1, key=lambda i: scores[i])
        parent1 = population[best1_idx]

        # Tournament 2
        indices2 = random.sample(range(len(population)), k)
        best2_idx = max(indices2, key=lambda i: scores[i])
        parent2 = population[best2_idx]

        return parent1, parent2

    def optimize(self) -> OptimizationResult:
        """Run genetic algorithm optimization"""
        logger.info(f"Starting genetic optimization...")
        logger.info(f"Population: {self.population_size}, Generations: {self.generations}")

        # Initialize population
        population = self._create_population()
        best_score = float('-inf')
        best_params = None
        convergence = []

        for gen in range(self.generations):
            # Evaluate population
            scores = []
            for individual in population:
                try:
                    score = self.objective_func(individual)
                    scores.append(score)
                except Exception as e:
                    logger.warning(f"Error evaluating params: {e}")
                    scores.append(float('-inf'))

            # Track best
            gen_best_idx = np.argmax(scores)
            gen_best_score = scores[gen_best_idx]

            if gen_best_score > best_score:
                best_score = gen_best_score
                best_params = population[gen_best_idx].copy()
                if self.verbose:
                    logger.info(f"Gen {gen+1}: New best score = {best_score:.4f}")

            convergence.append(best_score)

            # Early stopping if converged
            if len(convergence) > 20:
                recent_scores = convergence[-20:]
                if max(recent_scores) - min(recent_scores) < 0.001:
                    if self.verbose:
                        logger.info(f"Converged at generation {gen+1}")
                    break

            # Create next generation
            new_population = []

            # Elites
            elite_indices = np.argsort(scores)[-self.elite_count:]
            for idx in elite_indices:
                new_population.append(population[idx].copy())

            # Fill rest with crossover and mutation
            while len(new_population) < self.population_size:
                parent1, parent2 = self._select_parents(population, scores)
                child1, child2 = self._crossover(parent1, parent2)

                child1 = self._mutate(child1)
                child2 = self._mutate(child2)

                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)

            population = new_population

        # Convert params to appropriate types
        best_params_int = {}
        for name, value in best_params.items():
            if name.endswith('_period') or name.endswith('_ma'):
                best_params_int[name] = int(round(value))
            else:
                best_params_int[name] = round(value, 4)

        logger.info(f"Optimization complete. Best score: {best_score:.4f}")
        logger.info(f"Best params: {best_params_int}")

        return OptimizationResult(
            best_params=best_params_int,
            best_score=best_score,
            all_results=[],
            convergence=convergence
        )


class GridSearchOptimizer:
    """
    Grid Search optimization with parallel execution support.
    """

    def __init__(
        self,
        objective_func: Callable,
        param_grid: Dict[str, List[Any]],
        verbose: bool = True
    ):
        """
        Initialize grid search optimizer.

        Args:
            objective_func: Function that takes params dict and returns score
            param_grid: Dict of parameter names to list of values
            verbose: Print progress
        """
        self.objective_func = objective_func
        self.param_grid = param_grid
        self.verbose = verbose

        # Generate all combinations
        self.keys = list(param_grid.keys())
        self.values = list(param_grid.values())
        self.combinations = list(product(*self.values))

    def optimize(self) -> OptimizationResult:
        """Run grid search optimization"""
        logger.info(f"Starting grid search...")
        logger.info(f"Testing {len(self.combinations)} parameter combinations")

        results = []
        best_score = float('-inf')
        best_params = None

        for i, combo in enumerate(self.combinations):
            params = dict(zip(self.keys, combo))

            try:
                score = self.objective_func(params)
                results.append({'params': params, 'score': score})

                if score > best_score:
                    best_score = score
                    best_params = params
                    if self.verbose:
                        logger.info(f"[{i+1}/{len(self.combinations)}] New best: {score:.4f} - {params}")

            except Exception as e:
                logger.warning(f"Error with params {params}: {e}")

        # Sort results by score
        results.sort(key=lambda x: x['score'], reverse=True)

        if self.verbose:
            logger.info(f"\nTop 5 configurations:")
            for i, r in enumerate(results[:5]):
                logger.info(f"  {i+1}. Score={r['score']:.4f}, Params={r['params']}")

        return OptimizationResult(
            best_params=best_params,
            best_score=best_score,
            all_results=results,
            convergence=[r['score'] for r in results]
        )


class WalkForwardOptimizer:
    """
    Walk-forward optimization to prevent overfitting.

    Splits data into rolling train/test windows and optimizes
    on each training window, then tests on out-of-sample data.
    """

    def __init__(
        self,
        objective_func: Callable,
        param_grid: Dict[str, List[Any]],
        train_window: int = 252,  # ~1 year for daily data
        test_window: int = 63,     # ~3 months
        step: int = 21,           # Monthly step
        verbose: bool = True
    ):
        self.objective_func = objective_func
        self.param_grid = param_grid
        self.train_window = train_window
        self.test_window = test_window
        self.step = step
        self.verbose = verbose

    def optimize(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Run walk-forward optimization.

        Args:
            df: Full dataset

        Returns:
            DataFrame with optimization results per window
        """
        logger.info("Starting walk-forward optimization...")

        results = []
        n_samples = len(df)

        for train_end in range(self.train_window, n_samples - self.test_window, self.step):
            train_start = train_end - self.train_window
            test_end = min(train_end + self.test_window, n_samples)

            train_df = df.iloc[train_start:train_end]
            test_df = df.iloc[train_end:test_end]

            if self.verbose:
                logger.info(f"\nWindow: {train_df.index[0].date()} to {train_df.index[-1].date()}")

            # Grid search on training data
            grid_search = GridSearchOptimizer(
                objective_func=lambda p: self.objective_func(p, train_df),
                param_grid=self.param_grid,
                verbose=False
            )

            train_result = grid_search.optimize()
            best_params = train_result.best_params

            # Evaluate on test data
            try:
                test_score = self.objective_func(best_params, test_df)
            except:
                test_score = 0

            results.append({
                'train_start': train_df.index[0],
                'train_end': train_df.index[-1],
                'test_start': test_df.index[0],
                'test_end': test_df.index[-1],
                'train_score': train_result.best_score,
                'test_score': test_score,
                'best_params': best_params,
                'train_samples': len(train_df),
                'test_samples': len(test_df)
            })

            if self.verbose:
                logger.info(f"  Train Score: {train_result.best_score:.4f}")
                logger.info(f"  Test Score: {test_score:.4f}")

        # Create results DataFrame
        results_df = pd.DataFrame(results)

        # Summary statistics
        if self.verbose:
            logger.info("\n" + "="*60)
            logger.info("WALK-FORWARD SUMMARY")
            logger.info("="*60)
            logger.info(f"Average Train Score: {results_df['train_score'].mean():.4f}")
            logger.info(f"Average Test Score: {results_df['test_score'].mean():.4f}")
            logger.info(f"Train/Test Correlation: {results_df['train_score'].corr(results_df['test_score']):.4f}")

        return results_df


def create_objective_func(backtest_func: Callable, df: pd.DataFrame) -> Callable:
    """Create objective function for optimization"""
    def objective(params: Dict) -> float:
        """Return negative Sharpe Ratio for maximization"""
        try:
            result = backtest_func(df, params)
            # Use Sharpe Ratio as optimization target
            # Return negative because we're maximizing
            return -result.get('sharpe_ratio', 0)
        except:
            return float('-inf')

    return objective
