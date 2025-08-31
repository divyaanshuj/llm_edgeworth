#!/usr/bin/env python3
"""
Simple test of T=3 with no conversation resets
"""
from dotenv import load_dotenv
load_dotenv()

import time

def test_T3_simple():
    try:
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_collusion_environment import SequentialCollusionEnvironment
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_llm_agent import SequentialPricingAgent
        from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_prompts import get_sequential_prompts
        
        print("🧪 Testing T=3 with conversation context maintained")
        
        env = SequentialCollusionEnvironment(k=6, T=3, seed=42)
        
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
        
        for i in range(3):
            current_player = env.current_player
            current_agent = agents[current_player]
            
            print(f"Decision {i+1}: Player {current_player}, Messages: {len(current_agent.messages)}")
            
            start = time.time()
            result = current_agent.make_pricing_decision()
            duration = time.time() - start
            
            print(f"  ✅ {duration:.1f}s - Price: {result['price']:.3f}, Messages after: {len(current_agent.messages)}")
        
        print(f"🎉 Success! All 3 decisions completed")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    test_T3_simple()