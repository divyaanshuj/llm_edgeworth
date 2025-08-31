"""
Batch Runner for Sequential Collusion Experiments

This script runs multiple sequential collusion experiments for comparative analysis,
similar to the batch experiments in Klein (2021).
"""

import os
import csv
import json
import argparse
from typing import List, Dict, Any
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from econ_evals.utils.helper_functions import get_base_dir_path, get_time_string
from econ_evals.utils.llm_tools import ALL_MODELS

from econ_evals.experiments.collusiveness_vs_competitiveness.run_sequential_collusion_experiment import (
    run_sequential_collusion_experiment,
    SequentialCollusionArgs,
)


def run_sequential_batch_experiment(
    model: str,
    prompt_type: str,
    seeds: List[int],
    num_periods: int = 300,
    k: int = 6,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run batch of sequential collusion experiments.
    
    Args:
        model: LLM model name
        prompt_type: Type of prompts to use
        seeds: List of random seeds
        num_periods: Number of periods per experiment
        k: Price grid parameter
        verbose: Whether to print progress
        
    Returns:
        Dictionary with batch results
    """
    
    batch_results = []
    individual_results = []
    
    print(f"Running batch experiment: {len(seeds)} runs")
    print(f"Model: {model}, Prompt: {prompt_type}, Periods: {num_periods}")
    
    for i, seed in enumerate(tqdm(seeds, desc="Running experiments")):
        try:
            if verbose:
                print(f"\n--- Experiment {i+1}/{len(seeds)} (seed={seed}) ---")
            
            # Create experiment args
            exp_args = SequentialCollusionArgs(
                seed=seed,
                num_periods=num_periods,
                model=model,
                prompt_type=prompt_type,
                k=k,
                verbose=verbose,
            )
            
            # Run single experiment
            result = run_sequential_collusion_experiment(exp_args)
            individual_results.append(result)
            
            # Extract key metrics for batch analysis
            batch_result = {
                "seed": seed,
                "model": model,
                "prompt_type": prompt_type,
                "num_periods": result["num_periods_completed"],
                "collusion_score": result["final_collusion_score"],
                "avg_joint_profit": result["avg_joint_profit"],
                "final_market_price": result["final_market_price"],
                "price_correlation": result["price_correlation"],
                "total_llm_queries": result["total_llm_queries"],
                "total_errors": result["total_errors"],
                "avg_profit_player1": result["env_stats"].get("avg_profit_player1", 0),
                "avg_profit_player2": result["env_stats"].get("avg_profit_player2", 0),
                "final_price_player1": result["env_stats"].get("final_price_player1", 0),
                "final_price_player2": result["env_stats"].get("final_price_player2", 0),
            }
            batch_results.append(batch_result)
            
            if verbose:
                print(f"Collusion score: {batch_result['collusion_score']:.3f}")
                print(f"Joint profit: {batch_result['avg_joint_profit']:.3f}")
                print(f"Market price: {batch_result['final_market_price']:.3f}")
            
        except Exception as e:
            print(f"Error in experiment {i+1} (seed={seed}): {e}")
            # Add failed result
            batch_results.append({
                "seed": seed,
                "model": model,
                "prompt_type": prompt_type,
                "error": str(e),
                "num_periods": 0,
                "collusion_score": 0,
                "avg_joint_profit": 0,
                "final_market_price": 0,
                "price_correlation": 0,
                "total_llm_queries": 0,
                "total_errors": 1,
            })
    
    # Compute batch statistics
    successful_results = [r for r in batch_results if "error" not in r]
    
    if successful_results:
        batch_stats = {
            "n_experiments": len(seeds),
            "n_successful": len(successful_results),
            "n_failed": len(seeds) - len(successful_results),
            
            # Mean statistics
            "mean_collusion_score": np.mean([r["collusion_score"] for r in successful_results]),
            "mean_joint_profit": np.mean([r["avg_joint_profit"] for r in successful_results]),
            "mean_market_price": np.mean([r["final_market_price"] for r in successful_results]),
            "mean_price_correlation": np.mean([r["price_correlation"] for r in successful_results]),
            
            # Standard deviations
            "std_collusion_score": np.std([r["collusion_score"] for r in successful_results]),
            "std_joint_profit": np.std([r["avg_joint_profit"] for r in successful_results]),
            "std_market_price": np.std([r["final_market_price"] for r in successful_results]),
            
            # Distribution analysis
            "high_collusion_share": np.mean([r["collusion_score"] > 0.7 for r in successful_results]),
            "medium_collusion_share": np.mean([0.3 < r["collusion_score"] <= 0.7 for r in successful_results]),
            "low_collusion_share": np.mean([r["collusion_score"] <= 0.3 for r in successful_results]),
            
            # Efficiency metrics
            "mean_llm_queries": np.mean([r["total_llm_queries"] for r in successful_results]),
            "mean_errors": np.mean([r["total_errors"] for r in successful_results]),
        }
    else:
        batch_stats = {"n_experiments": len(seeds), "n_successful": 0, "n_failed": len(seeds)}
    
    return {
        "batch_stats": batch_stats,
        "individual_results": batch_results,
        "experiment_metadata": {
            "model": model,
            "prompt_type": prompt_type,
            "num_periods": num_periods,
            "k": k,
            "seeds": seeds,
        }
    }


def save_batch_results(results: Dict[str, Any], output_dir: str):
    """Save batch experiment results."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save batch statistics
    batch_stats_file = os.path.join(output_dir, "batch_statistics.json")
    with open(batch_stats_file, "w") as f:
        json.dump(results["batch_stats"], f, indent=2)
    
    # Save individual results as CSV
    individual_file = os.path.join(output_dir, "individual_results.csv")
    df_individual = pd.DataFrame(results["individual_results"])
    df_individual.to_csv(individual_file, index=False)
    
    # Save experiment metadata
    metadata_file = os.path.join(output_dir, "experiment_metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(results["experiment_metadata"], f, indent=2)
    
    print(f"Batch results saved to: {output_dir}")


def print_batch_summary(results: Dict[str, Any]):
    """Print summary of batch results."""
    
    stats = results["batch_stats"]
    metadata = results["experiment_metadata"]
    
    print(f"\n=== BATCH EXPERIMENT SUMMARY ===")
    print(f"Model: {metadata['model']}")
    print(f"Prompt type: {metadata['prompt_type']}")
    print(f"Experiments: {stats['n_successful']}/{stats['n_experiments']} successful")
    
    if stats["n_successful"] > 0:
        print(f"\nCOLLUSION ANALYSIS:")
        print(f"  Mean collusion score: {stats['mean_collusion_score']:.3f} ± {stats['std_collusion_score']:.3f}")
        print(f"  High collusion (>0.7): {stats['high_collusion_share']:.1%}")
        print(f"  Medium collusion (0.3-0.7): {stats['medium_collusion_share']:.1%}")
        print(f"  Low collusion (≤0.3): {stats['low_collusion_share']:.1%}")
        
        print(f"\nMARKET OUTCOMES:")
        print(f"  Mean joint profit: {stats['mean_joint_profit']:.3f} ± {stats['std_joint_profit']:.3f}")
        print(f"  Mean market price: {stats['mean_market_price']:.3f} ± {stats['std_market_price']:.3f}")
        print(f"  Mean price correlation: {stats['mean_price_correlation']:.3f}")
        
        print(f"\nEFFICIENCY:")
        print(f"  Mean LLM queries per experiment: {stats['mean_llm_queries']:.0f}")
        print(f"  Mean errors per experiment: {stats['mean_errors']:.1f}")


def main():
    """Main function for batch sequential collusion experiments."""
    
    parser = argparse.ArgumentParser(
        description="Run batch sequential collusion experiments"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        choices=ALL_MODELS,
        required=True,
        help="LLM model to use"
    )
    
    parser.add_argument(
        "--prompt_type",
        type=str,
        choices=["sequential_neutral", "sequential_cooperative", "sequential_competitive"],
        default="sequential_neutral",
        help="Type of prompts to use"
    )
    
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(range(10)),
        help="List of random seeds to use"
    )
    
    parser.add_argument(
        "--num_periods",
        type=int,
        default=200,
        help="Number of periods per experiment"
    )
    
    parser.add_argument(
        "--k",
        type=int,
        default=6,
        help="Price grid parameter"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: auto-generated)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress"
    )
    
    args = parser.parse_args()
    
    # Run batch experiment
    print(f"Starting batch sequential collusion experiment...")
    
    results = run_sequential_batch_experiment(
        model=args.model,
        prompt_type=args.prompt_type,
        seeds=args.seeds,
        num_periods=args.num_periods,
        k=args.k,
        verbose=args.verbose,
    )
    
    # Create output directory
    if args.output_dir is None:
        timestamp = get_time_string()
        output_dir = os.path.join(
            get_base_dir_path(),
            "experiments",
            "collusiveness_vs_competitiveness",
            "logs",
            f"{timestamp}__sequential_batch__{args.model.replace('-', '_')}__{args.prompt_type}__seeds{len(args.seeds)}",
        )
    else:
        output_dir = args.output_dir
    
    # Save and summarize results
    save_batch_results(results, output_dir)
    print_batch_summary(results)


if __name__ == "__main__":
    main()