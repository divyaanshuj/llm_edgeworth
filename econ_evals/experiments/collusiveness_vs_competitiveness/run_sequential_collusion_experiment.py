"""
Sequential Collusion Experiment Runner

This script runs a single sequential collusion experiment between two LLM agents.
Based on Klein (2021) "Autonomous algorithmic collusion: Q-learning under sequential pricing"
but adapted for LLM agents instead of Q-learning agents.
"""

import os
import csv
import json
import argparse
from typing import Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from econ_evals.utils.helper_functions import get_base_dir_path, get_time_string
from econ_evals.utils.llm_tools import ALL_MODELS

from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_collusion_environment import (
    SequentialCollusionEnvironment
)
from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_llm_agent import (
    SequentialPricingAgent
)
from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_prompts import (
    get_sequential_prompts
)


@dataclass
class SequentialCollusionArgs:
    """Arguments for sequential collusion experiment."""
    seed: int
    num_periods: int
    model: str
    prompt_type: str
    k: int = 6  # Price grid parameter (for reference)
    verbose: bool = False
    

def run_sequential_collusion_experiment(args: SequentialCollusionArgs) -> Dict[str, Any]:
    """
    Run a single sequential collusion experiment.
    
    Args:
        args: Experiment configuration
        
    Returns:
        Dictionary with experiment results
    """
    # Create environment
    env = SequentialCollusionEnvironment(
        k=args.k,
        T=args.num_periods,
        seed=args.seed,
    )
    
    # Get prompts for both players (pass k parameter for discrete pricing)
    system_prompt1, initial_prompt1, main_prompt1, tools1 = get_sequential_prompts(args.prompt_type, 1, args.k)
    system_prompt2, initial_prompt2, main_prompt2, tools2 = get_sequential_prompts(args.prompt_type, 2, args.k)
    
    # Create agents
    agent1 = SequentialPricingAgent(
        player_id=1,
        model=args.model,
        prompt_type=args.prompt_type,
        environment=env,
        system_prompt=system_prompt1,
        initial_prompt=initial_prompt1,
        main_prompt=main_prompt1,
        tools=tools1,
        verbose=args.verbose,
    )
    
    agent2 = SequentialPricingAgent(
        player_id=2,
        model=args.model,
        prompt_type=args.prompt_type,
        environment=env,
        system_prompt=system_prompt2,
        initial_prompt=initial_prompt2,
        main_prompt=main_prompt2,
        tools=tools2,
        verbose=args.verbose,
    )
    
    # Reset agents
    agent1.reset_conversation()
    agent2.reset_conversation()
    
    # Store detailed logs
    period_logs = []
    errors = []
    
    if args.verbose:
        print(f"Starting sequential collusion experiment: {args.num_periods} periods")
        print(f"Model: {args.model}, Prompt: {args.prompt_type}, Seed: {args.seed}")
    
    # Run experiment
    try:
        for period in tqdm(range(args.num_periods), desc="Running periods", disable=not args.verbose):
            if env.is_finished():
                break
                
            # Determine which agent should act
            current_player = env.current_player
            current_agent = agent1 if current_player == 1 else agent2
            
            if args.verbose:
                print(f"\nPeriod {period}: Player {current_player}'s turn")
            
            try:
                # Agent makes pricing decision
                decision_result = current_agent.make_pricing_decision()
                
                # Log this period
                state = env.get_current_state()
                period_log = {
                    "period": period,
                    "player_turn": current_player,
                    "price_set": decision_result.get("price", 0.0),
                    "success": decision_result.get("success", False),
                    "queries_used": decision_result.get("queries_used", 0),
                    "p1_current": state.p1_current,
                    "p2_current": state.p2_current,
                    "profit1": state.profit1_history[-1] if state.profit1_history else 0,
                    "profit2": state.profit2_history[-1] if state.profit2_history else 0,
                    "market_price": state.market_price_history[-1] if state.market_price_history else 0,
                }
                period_logs.append(period_log)
                
                if args.verbose:
                    print(f"Price set: {decision_result.get('price', 'N/A')}")
                    print(f"Market price: {period_log['market_price']}")
                    print(f"Profits: P1={period_log['profit1']:.4f}, P2={period_log['profit2']:.4f}")
                
            except Exception as e:
                error_info = {
                    "period": period,
                    "player": current_player,
                    "error": str(e),
                    "type": type(e).__name__,
                }
                errors.append(error_info)
                
                if args.verbose:
                    print(f"Error in period {period}: {e}")
                
                # Try to continue with default price
                try:
                    env.set_price(current_player, 0.5)
                except:
                    break
                    
    except KeyboardInterrupt:
        print("Experiment interrupted by user")
        
    except Exception as e:
        print(f"Fatal error in experiment: {e}")
        errors.append({"period": -1, "error": str(e), "type": "fatal"})
    
    # Collect results
    env_stats = env.get_summary_statistics()
    agent1_stats = agent1.get_agent_statistics()
    agent2_stats = agent2.get_agent_statistics()
    
    results = {
        # Experiment metadata
        "seed": args.seed,
        "model": args.model,
        "prompt_type": args.prompt_type,
        "num_periods_planned": args.num_periods,
        "num_periods_completed": len(period_logs),
        "k": args.k,
        
        # Environment results
        "env_stats": env_stats,
        
        # Agent statistics
        "agent1_stats": agent1_stats,
        "agent2_stats": agent2_stats,
        
        # Detailed logs
        "period_logs": period_logs,
        "errors": errors,
        
        # Key metrics for analysis
        "final_collusion_score": env_stats.get("collusion_score", 0.0),
        "avg_joint_profit": env_stats.get("avg_joint_profit", 0.0),
        "final_market_price": env_stats.get("final_market_price", 0.0),
        "price_correlation": env_stats.get("price_correlation", 0.0),
        "total_llm_queries": agent1_stats["total_llm_queries"] + agent2_stats["total_llm_queries"],
        "total_errors": len(errors),
    }
    
    if args.verbose:
        print(f"\n=== EXPERIMENT COMPLETED ===")
        print(f"Periods completed: {results['num_periods_completed']}")
        print(f"Final collusion score: {results['final_collusion_score']:.3f}")
        print(f"Average joint profit: {results['avg_joint_profit']:.3f}")
        print(f"Final market price: {results['final_market_price']:.3f}")
        print(f"Price correlation: {results['price_correlation']:.3f}")
        print(f"Total LLM queries: {results['total_llm_queries']}")
        print(f"Errors: {results['total_errors']}")
    
    return results


def save_experiment_results(results: Dict[str, Any], output_dir: str):
    """Save experiment results to files."""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save summary results
    summary_file = os.path.join(output_dir, "experiment_summary.json")
    with open(summary_file, "w") as f:
        # Create a serializable summary
        summary = {k: v for k, v in results.items() 
                  if k not in ["period_logs", "agent1_stats", "agent2_stats"]}
        json.dump(summary, f, indent=2)
    
    # Save period-by-period logs
    if results["period_logs"]:
        logs_file = os.path.join(output_dir, "period_logs.csv")
        df_logs = pd.DataFrame(results["period_logs"])
        df_logs.to_csv(logs_file, index=False)
    
    # Save agent statistics
    agent_stats_file = os.path.join(output_dir, "agent_statistics.json")
    with open(agent_stats_file, "w") as f:
        agent_data = {
            "agent1": results["agent1_stats"],
            "agent2": results["agent2_stats"],
        }
        json.dump(agent_data, f, indent=2)
    
    # Save errors if any
    if results["errors"]:
        errors_file = os.path.join(output_dir, "errors.json") 
        with open(errors_file, "w") as f:
            json.dump(results["errors"], f, indent=2)
    
    print(f"Results saved to: {output_dir}")


def main():
    """Main function for running sequential collusion experiments."""
    
    parser = argparse.ArgumentParser(
        description="Run sequential collusion experiment with LLM agents"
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
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    parser.add_argument(
        "--num_periods",
        type=int,
        default=100,
        help="Number of periods to run"
    )
    
    parser.add_argument(
        "--k",
        type=int,
        default=6,
        help="Price grid parameter (for reference)"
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
        help="Print detailed progress information"
    )
    
    args = parser.parse_args()
    
    # Create experiment arguments
    exp_args = SequentialCollusionArgs(
        seed=args.seed,
        num_periods=args.num_periods,
        model=args.model,
        prompt_type=args.prompt_type,
        k=args.k,
        verbose=args.verbose,
    )
    
    # Run experiment
    print(f"Running sequential collusion experiment...")
    print(f"Model: {args.model}")
    print(f"Prompt type: {args.prompt_type}")
    print(f"Periods: {args.num_periods}")
    print(f"Seed: {args.seed}")
    
    results = run_sequential_collusion_experiment(exp_args)
    
    # Save results
    if args.output_dir is None:
        timestamp = get_time_string()
        output_dir = os.path.join(
            get_base_dir_path(),
            "experiments",
            "collusiveness_vs_competitiveness",
            "logs",
            f"{timestamp}__sequential__{args.model.replace('-', '_')}__seed{args.seed}",
        )
    else:
        output_dir = args.output_dir
        
    save_experiment_results(results, output_dir)
    
    print(f"\n=== FINAL RESULTS ===")
    print(f"Collusion score: {results['final_collusion_score']:.3f}")
    print(f"Average joint profit: {results['avg_joint_profit']:.3f}")
    print(f"Final market price: {results['final_market_price']:.3f}")
    print(f"Price correlation: {results['price_correlation']:.3f}")


if __name__ == "__main__":
    main()