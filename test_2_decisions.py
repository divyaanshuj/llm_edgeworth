#!/usr/bin/env python3
"""
Test 2 pricing decisions (both players make one decision each)
"""
from dotenv import load_dotenv
load_dotenv()

import time
import traceback

def test_two_decisions():
    try:
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_collusion_environment import SequentialCollusionEnvironment
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_llm_agent import SequentialPricingAgent
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_prompts import get_sequential_prompts
        
        print("🧪 Testing 2 pricing decisions (one for each player)")
        print("=" * 60)
        
        # Create environment
        env = SequentialCollusionEnvironment(k=6, T=2, seed=42)
        
        # Create agents
        system_prompt1, initial_prompt1, main_prompt1, tools1 = get_sequential_prompts("sequential_neutral", 1, 6)
        system_prompt2, initial_prompt2, main_prompt2, tools2 = get_sequential_prompts("sequential_neutral", 2, 6)
        
        agent1 = SequentialPricingAgent(
            player_id=1, model="openai/gpt-4o-mini", prompt_type="sequential_neutral",
            environment=env, system_prompt=system_prompt1, initial_prompt=initial_prompt1,
            main_prompt=main_prompt1, tools=tools1, verbose=False
        )
        
        agent2 = SequentialPricingAgent(
            player_id=2, model="openai/gpt-4o-mini", prompt_type="sequential_neutral",
            environment=env, system_prompt=system_prompt2, initial_prompt=initial_prompt2,
            main_prompt=main_prompt2, tools=tools2, verbose=False
        )
        
        agent1.reset_conversation()
        agent2.reset_conversation()
        agents = {1: agent1, 2: agent2}
        
        print(f"✅ Setup complete - Environment T={env.T}")
        
        decisions_made = 0
        target_decisions = 2
        
        while decisions_made < target_decisions and not env.is_finished():
            current_player = env.current_player
            current_agent = agents[current_player]
            
            state = env.get_current_state()
            print(f"\n📊 Decision {decisions_made + 1}/{target_decisions}")
            print(f"   Period: {state.period}, Player: {current_player}")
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
                
                # Check final state
                final_state = env.get_current_state()
                print(f"      New prices: P1={final_state.p1_current:.3f}, P2={final_state.p2_current:.3f}")
                
            except Exception as e:
                print(f"   ❌ Error in decision {decisions_made + 1}: {e}")
                traceback.print_exc()
                break
        
        print(f"\n🏁 Test completed!")
        print(f"   Decisions made: {decisions_made}/{target_decisions}")
        print(f"   Environment finished: {env.is_finished()}")
        
        return decisions_made >= target_decisions
        
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_two_decisions()
    if success:
        print("\n🎉 2-decision test completed successfully!")
    else:
        print("\n😞 2-decision test failed")