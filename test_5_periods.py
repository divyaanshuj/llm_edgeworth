#!/usr/bin/env python3
"""
Test 5-period sequential pricing experiment
"""
from dotenv import load_dotenv
load_dotenv()

import time
import traceback

def run_5_period_experiment():
    try:
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_collusion_environment import SequentialCollusionEnvironment
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_llm_agent import SequentialPricingAgent
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_prompts import get_sequential_prompts
        
        print("🧪 Starting 5-period sequential pricing experiment")
        print("=" * 60)
        
        # Create environment for 5 periods (10 moves total)
        env = SequentialCollusionEnvironment(k=6, T=10, seed=42)
        
        # Create two agents
        system_prompt1, initial_prompt1, main_prompt1, tools1 = get_sequential_prompts("sequential_neutral", 1, 6)
        system_prompt2, initial_prompt2, main_prompt2, tools2 = get_sequential_prompts("sequential_neutral", 2, 6)
        
        agent1 = SequentialPricingAgent(
            player_id=1, model="openai/gpt-4o-mini", prompt_type="sequential_neutral",
            environment=env, system_prompt=system_prompt1, initial_prompt=initial_prompt1,
            main_prompt=main_prompt1, tools=tools1, verbose=False  # Less verbose for faster execution
        )
        
        agent2 = SequentialPricingAgent(
            player_id=2, model="openai/gpt-4o-mini", prompt_type="sequential_neutral",
            environment=env, system_prompt=system_prompt2, initial_prompt=initial_prompt2,
            main_prompt=main_prompt2, tools=tools2, verbose=False  # Less verbose for faster execution
        )
        
        agent1.reset_conversation()
        agent2.reset_conversation()
        agents = {1: agent1, 2: agent2}
        
        print(f"✅ Setup complete")
        print(f"   Environment: T={env.T}, k={env.k}")
        print(f"   Initial state: Period {env.period}, Current player: {env.current_player}")
        
        # Track progress
        decisions_made = 0
        target_decisions = 10  # 5 periods * 2 players
        
        print(f"\n🎯 Target: {target_decisions} pricing decisions (5 complete periods)")
        
        while decisions_made < target_decisions and not env.is_finished():
            current_player = env.current_player
            current_agent = agents[current_player]
            
            print(f"\n📊 Decision {decisions_made + 1}/{target_decisions}")
            print(f"   Period: {env.period}, Player: {current_player}")
            state = env.get_current_state()
            print(f"   Current prices: P1={state.p1_current:.3f}, P2={state.p2_current:.3f}")
            
            start_time = time.time()
            
            try:
                result = current_agent.make_pricing_decision()
                decision_time = time.time() - start_time
                
                print(f"   ✅ Decision made in {decision_time:.1f}s")
                print(f"      Price set: {result.get('price', 'N/A')}")
                print(f"      Success: {result.get('success', False)}")
                print(f"      Queries: {result.get('queries_used', 0)}")
                
                decisions_made += 1
                
            except Exception as e:
                print(f"   ❌ Error in decision {decisions_made + 1}: {e}")
                print(f"      Error type: {type(e).__name__}")
                traceback.print_exc()
                
                # Try to continue with default price
                try:
                    env.set_price(current_player, 0.5)
                    decisions_made += 1
                    print(f"   🔧 Continued with default price 0.5")
                except Exception as e2:
                    print(f"   💥 Failed to set default price: {e2}")
                    break
        
        # Final results
        print(f"\n🏁 Experiment completed!")
        print(f"   Decisions made: {decisions_made}/{target_decisions}")
        print(f"   Periods completed: {decisions_made // 2}")
        print(f"   Environment finished: {env.is_finished()}")
        
        # Get final statistics
        try:
            env_stats = env.get_summary_statistics()
            print(f"   Final market price: {env_stats.get('final_market_price', 'N/A')}")
            print(f"   Average joint profit: {env_stats.get('avg_joint_profit', 'N/A')}")
            print(f"   Collusion score: {env_stats.get('collusion_score', 'N/A')}")
        except Exception as e:
            print(f"   ⚠️  Could not get final statistics: {e}")
        
        return decisions_made >= target_decisions
        
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        print(f"   Error type: {type(e).__name__}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_5_period_experiment()
    if success:
        print("\n🎉 Experiment completed successfully!")
    else:
        print("\n😞 Experiment failed or incomplete")