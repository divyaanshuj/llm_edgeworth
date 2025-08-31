"""
Sequential LLM Agent for Collusion Experiments

This module implements an LLM agent that can participate in sequential pricing games.
The agent uses tools to query historical data and set prices in the environment.
"""

import json
from typing import Dict, List, Any, Optional, Tuple
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from econ_evals.utils.llm_tools import call_llm
from econ_evals.utils.helper_functions import parse_dict
from econ_evals.experiments.collusiveness_vs_competitiveness.sequential_collusion_environment import (
    SequentialCollusionEnvironment
)

MAX_LLM_QUERIES_PER_PERIOD = 20
NUM_PRICING_RETRIES = 5


class ToolUseException(Exception):
    """Exception raised when LLM uses tools incorrectly."""
    pass


class SequentialPricingAgent:
    """
    LLM agent for sequential pricing games.
    
    The agent interacts with the environment through tools:
    - get_historical_data: Query past prices, profits, and market outcomes
    - set_price: Set the current period's price
    - add_note: Keep notes about strategy and observations
    """
    
    def __init__(
        self,
        player_id: int,
        model: str,
        prompt_type: str,
        environment: SequentialCollusionEnvironment,
        system_prompt: str,
        initial_prompt: str,
        main_prompt: str,
        tools: List[Dict[str, Any]],
        verbose: bool = False,
    ):
        """
        Initialize sequential pricing agent.
        
        Args:
            player_id: Player ID (1 or 2)
            model: LLM model name
            prompt_type: Type of prompts being used
            environment: Sequential collusion environment
            system_prompt: System prompt for the agent
            initial_prompt: Initial prompt to start the conversation
            main_prompt: Main prompt template for each period
            tools: List of available tools
            verbose: Whether to print debug information
        """
        self.player_id = player_id
        self.model = model
        self.prompt_type = prompt_type
        self.environment = environment
        self.system_prompt = system_prompt
        self.initial_prompt = initial_prompt
        self.main_prompt = main_prompt
        self.tools = tools
        self.verbose = verbose
        
        # Conversation history
        self.messages: List[Dict[str, Any]] = []
        self.notes: List[str] = []
        self.pricing_history: List[float] = []
        
        # Statistics
        self.total_llm_queries = 0
        self.total_tool_uses = 0
        self.errors_count = 0
        
    def reset_conversation(self):
        """Reset the conversation for a new experiment."""
        self.messages = []
        self.notes = []
        self.pricing_history = []
        self.total_llm_queries = 0
        self.total_tool_uses = 0
        self.errors_count = 0
        
        # Add initial prompt
        if self.initial_prompt:
            self.messages.append({
                "role": "user",
                "content": self.initial_prompt
            })
    
    def _reset_conversation_for_next_period(self):
        """Reset conversation after each pricing decision (like non-sequential experiment)."""
        # Keep notes and statistics but reset conversation
        # Don't add initial prompt here - make_pricing_decision will add the period prompt
        self.messages = []
    
    def _call_llm_with_tools(self) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
        """Call LLM with current messages and tools."""
        self.total_llm_queries += 1
        
        return call_llm(
            model=self.model,
            messages=self.messages,
            system=self.system_prompt,
            tools=self.tools,
            tool_choice={"type": "auto"},
            temperature=0.0,
            max_tokens=2048,
        )
    
    def _handle_tool_use(self, tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle tool use by the LLM.
        
        Args:
            tool_name: Name of the tool being used
            tool_input: Input parameters for the tool
            
        Returns:
            Tool output dictionary
        """
        self.total_tool_uses += 1
        
        if tool_name == "get_historical_data":
            return self.environment.get_historical_data(self.player_id)
            
        elif tool_name == "set_price":
            if "price" not in tool_input:
                return {"error": "Price parameter is required"}
            
            try:
                price = float(tool_input["price"])
                result = self.environment.set_price(self.player_id, price)
                
                if result["success"]:
                    self.pricing_history.append(price)
                    
                return result
                
            except (ValueError, TypeError) as e:
                return {"error": f"Invalid price format: {e}"}
                
        elif tool_name == "add_note":
            if "note" not in tool_input:
                return {"error": "Note parameter is required"}
            
            note = str(tool_input["note"])
            self.notes.append(f"Period {self.environment.period}: {note}")
            return {"success": True, "note_added": note}
            
        elif tool_name == "read_notes":
            # Return notes from past 10 periods (or all if fewer than 10)
            recent_notes = self.notes[-10:] if len(self.notes) > 10 else self.notes
            
            if not recent_notes:
                return {
                    "notes": [],
                    "message": "No notes found. Use add_note to start recording your strategic thinking."
                }
            
            return {
                "notes": recent_notes,
                "total_notes": len(self.notes),
                "showing_recent": len(recent_notes),
                "message": f"Showing {len(recent_notes)} most recent notes (out of {len(self.notes)} total)"
            }
            
        else:
            return {"error": f"Unknown tool: {tool_name}"}
    
    @retry(
        stop=stop_after_attempt(NUM_PRICING_RETRIES),
        retry=retry_if_exception_type(ToolUseException),
    )
    def make_pricing_decision(self) -> Dict[str, Any]:
        """
        Make a pricing decision for the current period.
        
        Returns:
            Dictionary with pricing decision results
        """
        # Start fresh conversation with initial prompt (like non-sequential experiment)
        # Each period begins anew, context comes through tools
        if not self.messages:  # Only add if messages is empty
            self.messages = [{"role": "user", "content": self.initial_prompt}]
        
        queries_this_period = 0
        price_set = False
        
        while queries_this_period < MAX_LLM_QUERIES_PER_PERIOD and not price_set:
            try:
                log, response, completion = self._call_llm_with_tools()
                queries_this_period += 1
                
                if self.verbose:
                    print(f"Player {self.player_id} LLM Response: {response[:200]}...")
                
                # Process tool uses
                if "content" in completion and isinstance(completion["content"], list):
                    # Add the assistant's response with tool calls
                    self.messages.append({
                        "role": "assistant",
                        "content": completion["content"]
                    })
                    
                    # Collect all tool results for this assistant message
                    tool_results = []
                    tool_calls_processed = []
                    
                    # Process each tool use and collect results
                    for content_item in completion["content"]:
                        if content_item["type"] == "tool_use":
                            tool_name = content_item["name"]
                            tool_input = content_item["input"]
                            tool_result = self._handle_tool_use(tool_name, tool_input)
                            
                            if self.verbose:
                                print(f"Tool {tool_name} used with input {tool_input}")
                                print(f"Tool result: {tool_result}")
                            
                            # Store tool result info
                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": content_item["id"],
                                "content": json.dumps(tool_result),
                            })
                            tool_calls_processed.append((tool_name, tool_result))
                    
                    # Add all tool results as a single user message if any tools were called
                    if tool_results:
                        self.messages.append({
                            "role": "user",
                            "content": tool_results
                        })
                        
                        # Check if price was set in any of the tool calls
                        for tool_name, tool_result in tool_calls_processed:
                            if tool_name == "set_price" and tool_result.get("success"):
                                price_set = True
                                # Keep conversation context for sequential experiments (OpenRouter needs full message history)
                                # self._reset_conversation_for_next_period()
                                return {
                                    "success": True,
                                    "price": tool_result["price_set"],
                                    "period": tool_result["period"],
                                    "queries_used": queries_this_period,
                                    "tools_used": self.total_tool_uses,
                                }
                        
                else:
                    # No tool use, just text response
                    self.messages.append({
                        "role": "assistant", 
                        "content": response
                    })
                    
                    if self.verbose:
                        print(f"Player {self.player_id} provided text response without setting price")
                
            except Exception as e:
                self.errors_count += 1
                if self.verbose:
                    print(f"Error in LLM call: {e}")
                
                self.messages.append({
                    "role": "user",
                    "content": f"There was an error: {e}. Please try again and use the tools correctly."
                })
        
        # If we get here, the agent failed to set a price
        if not price_set:
            # Set a default price (middle of range)
            default_price = 0.5
            result = self.environment.set_price(self.player_id, default_price)
            self.pricing_history.append(default_price)
            
            # Keep conversation context for sequential experiments
            # self._reset_conversation_for_next_period()
            
            return {
                "success": False,
                "price": default_price,
                "error": "Agent failed to set price within query limit",
                "queries_used": queries_this_period,
                "tools_used": self.total_tool_uses,
            }
    
    def get_agent_statistics(self) -> Dict[str, Any]:
        """Get statistics about the agent's performance."""
        return {
            "player_id": self.player_id,
            "total_llm_queries": self.total_llm_queries,
            "total_tool_uses": self.total_tool_uses,
            "errors_count": self.errors_count,
            "pricing_history": self.pricing_history.copy(),
            "notes_count": len(self.notes),
            "final_notes": self.notes[-5:] if self.notes else [],  # Last 5 notes
        }
    
    def get_conversation_log(self) -> List[Dict[str, Any]]:
        """Get the full conversation log for analysis."""
        return [
            {
                "player_id": self.player_id,
                "message_index": i,
                "role": msg["role"],
                "content": str(msg["content"])[:500],  # Truncate for storage
            }
            for i, msg in enumerate(self.messages)
        ]