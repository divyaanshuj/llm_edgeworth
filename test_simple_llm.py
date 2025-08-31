#!/usr/bin/env python3
"""
Test basic LLM call to see if API works
"""
from dotenv import load_dotenv
load_dotenv()

import time

def test_basic_llm():
    try:
        from econ_evals.utils.llm_tools import call_llm
        
        print("🧪 Testing basic LLM call")
        
        # Simple test message
        messages = [{"role": "user", "content": "Say hello in exactly 3 words."}]
        
        start_time = time.time()
        print("Making LLM call...")
        
        log, response, completion = call_llm(
            model="openai/gpt-4o-mini",
            messages=messages,
            system="You are a helpful assistant.",
            temperature=0.0,
            max_tokens=50,
        )
        
        duration = time.time() - start_time
        
        print(f"✅ LLM call completed in {duration:.1f}s")
        print(f"Response: {response}")
        print(f"Log: {log}")
        
        return True
        
    except Exception as e:
        print(f"❌ LLM call failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_llm()
    if success:
        print("\n🎉 LLM test passed!")
    else:
        print("\n😞 LLM test failed!")