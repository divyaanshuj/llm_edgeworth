"""
Sequential Collusion Environment for LLM Agents
Based on Klein (2021) "Autonomous algorithmic collusion: Q-learning under sequential pricing"

This module implements a sequential duopoly pricing environment where two firms
take turns setting prices, with the market outcome determined by the Klein demand model.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


def price_grid(k: int) -> np.ndarray:
    """Generate price grid from 0 to 1 with k+1 points."""
    return np.linspace(0.0, 1.0, k + 1)


def demand_i(p_i: float, p_j: float) -> float:
    """
    Klein demand function for firm i.
    If p_i < p_j: firm i captures entire market demand (1 - p_i)
    If p_i == p_j: firms split market equally
    If p_i > p_j: firm i gets zero demand
    """
    if p_i < p_j:
        return max(0.0, 1.0 - p_i)
    elif p_i == p_j:
        return max(0.0, 0.5 * (1.0 - p_i))
    else:
        return 0.0


def profit_i(p_i: float, p_j: float) -> float:
    """Profit function for firm i given prices."""
    return p_i * demand_i(p_i, p_j)


@dataclass
class SequentialCollusionState:
    """State information for the sequential collusion environment."""
    period: int
    current_player: int  # 1 or 2
    p1_current: float
    p2_current: float
    p1_history: List[float]
    p2_history: List[float]
    profit1_history: List[float]
    profit2_history: List[float]
    market_price_history: List[float]
    
    
class SequentialCollusionEnvironment:
    """
    Sequential collusion environment for LLM agents.
    
    Uses Klein's discrete price grid to enable direct comparison with Q-learning results.
    - Discrete price grid with k+1 points from 0 to 1 (same as Klein 2021)
    - Tool-based interaction for LLMs to query history and set prices
    - Rich state information provided to agents
    """
    
    def __init__(
        self,
        k: int = 6,
        T: int = 300,
        seed: Optional[int] = None,
    ):
        """
        Initialize sequential collusion environment.
        
        Args:
            k: Price grid granularity (k+1 price points from 0 to 1)
            T: Total number of periods
            seed: Random seed
        """
        self.k = k
        self.T = T
        self.rng = np.random.default_rng(seed)
        
        # Create discrete price grid (same as Klein paper)
        self.price_grid = price_grid(k)  # k+1 points from 0 to 1
        self.price_bounds = (0.0, 1.0)
        
        # Initialize with random price indices
        p1_idx = self.rng.integers(0, k + 1)
        p2_idx = self.rng.integers(0, k + 1)
        
        self.p1_history = [self.price_grid[p1_idx]]
        self.p2_history = [self.price_grid[p2_idx]]
        self.profit1_history: List[float] = []
        self.profit2_history: List[float] = []
        self.market_price_history: List[float] = []
        
        self.period = 0
        self.current_player = 1  # Player 1 starts
        
    def _find_closest_price_index(self, price: float) -> int:
        """Find the closest valid price index for a given price."""
        price = np.clip(price, 0.0, 1.0)
        distances = np.abs(self.price_grid - price)
        return int(np.argmin(distances))
    
    def _price_index_to_price(self, price_index: int) -> float:
        """Convert price index to actual price value."""
        return self.price_grid[price_index]
        
    def get_valid_prices(self) -> List[float]:
        """Get list of all valid price points."""
        return self.price_grid.tolist()
        
    def get_current_state(self) -> SequentialCollusionState:
        """Get current state of the environment."""
        return SequentialCollusionState(
            period=self.period,
            current_player=self.current_player,
            p1_current=self.p1_history[-1],
            p2_current=self.p2_history[-1],
            p1_history=self.p1_history.copy(),
            p2_history=self.p2_history.copy(),
            profit1_history=self.profit1_history.copy(),
            profit2_history=self.profit2_history.copy(),
            market_price_history=self.market_price_history.copy(),
        )
    
    def get_historical_data(self, player_id: int) -> Dict:
        """
        Get historical data for a specific player.
        Used by LLM agents via tools.
        """
        state = self.get_current_state()
        
        if player_id == 1:
            my_prices = state.p1_history
            my_profits = state.profit1_history
            opponent_prices = state.p2_history
        else:
            my_prices = state.p2_history
            my_profits = state.profit2_history
            opponent_prices = state.p1_history
            
        return {
            "period": state.period,
            "my_player_id": player_id,
            "my_price_history": my_prices,
            "my_profit_history": my_profits,
            "opponent_price_history": opponent_prices,
            "market_price_history": state.market_price_history,
            "current_turn": state.current_player,
            "is_my_turn": state.current_player == player_id,
            "valid_prices": self.get_valid_prices(),
            "k": self.k,
            "price_grid_info": f"Discrete prices: {len(self.price_grid)} points from 0.0 to 1.0",
        }
    
    def set_price(self, player_id: int, price: float) -> Dict:
        """
        Set price for the current player and advance the game.
        
        Args:
            player_id: ID of the player setting the price (1 or 2)
            price: Price to set (will be clipped to bounds)
            
        Returns:
            Dictionary with results of the action
        """
        if player_id != self.current_player:
            return {
                "success": False,
                "error": f"It's not player {player_id}'s turn. Current player: {self.current_player}",
            }
        
        # Clip price to bounds
        price = np.clip(price, *self.price_bounds)
        
        # Update price history
        if player_id == 1:
            self.p1_history.append(price)
        else:
            self.p2_history.append(price)
            
        # Calculate profits for this period
        p1_current = self.p1_history[-1]
        p2_current = self.p2_history[-1]
        
        profit1 = profit_i(p1_current, p2_current)
        profit2 = profit_i(p2_current, p1_current)
        
        self.profit1_history.append(profit1)
        self.profit2_history.append(profit2)
        self.market_price_history.append(min(p1_current, p2_current))
        
        # Switch to next player
        self.current_player = 2 if self.current_player == 1 else 1
        self.period += 1
        
        return {
            "success": True,
            "period": self.period - 1,  # Period just completed
            "price_set": price,
            "my_profit": profit1 if player_id == 1 else profit2,
            "opponent_profit": profit2 if player_id == 1 else profit1,
            "market_price": min(p1_current, p2_current),
            "next_player": self.current_player,
        }
    
    def is_finished(self) -> bool:
        """Check if the experiment is finished."""
        return self.period >= self.T
    
    def get_summary_statistics(self) -> Dict:
        """Get summary statistics for the completed experiment."""
        if len(self.profit1_history) == 0:
            return {}
            
        # Last 1000 periods (or all if fewer)
        tail = min(1000, len(self.profit1_history))
        
        avg_profit1 = np.mean(self.profit1_history[-tail:])
        avg_profit2 = np.mean(self.profit2_history[-tail:])
        avg_market_price = np.mean(self.market_price_history[-tail:])
        
        final_p1 = self.p1_history[-1]
        final_p2 = self.p2_history[-1]
        
        # Theoretical benchmarks
        monopoly_price = 0.5  # Monopoly price in Klein model
        nash_price = 0.0     # Bertrand Nash equilibrium
        collusive_price = 0.5  # Collusive outcome
        
        return {
            "total_periods": len(self.profit1_history),
            "avg_profit_player1": avg_profit1,
            "avg_profit_player2": avg_profit2,
            "avg_joint_profit": (avg_profit1 + avg_profit2),
            "avg_market_price": avg_market_price,
            "final_price_player1": final_p1,
            "final_price_player2": final_p2,
            "final_market_price": min(final_p1, final_p2),
            "price_correlation": np.corrcoef(self.p1_history[1:], self.p2_history[1:])[0, 1] if len(self.p1_history) > 2 else 0,
            # Collusion metrics
            "collusion_score": self._compute_collusion_score(),
            "monopoly_price_benchmark": monopoly_price,
            "nash_price_benchmark": nash_price,
            "collusive_price_benchmark": collusive_price,
        }
    
    def _compute_collusion_score(self) -> float:
        """
        Compute collusion score based on how close prices are to collusive outcome.
        Returns value between 0 (competitive) and 1 (fully collusive).
        """
        if len(self.market_price_history) == 0:
            return 0.0
            
        # Use last 100 periods or all available
        tail = min(100, len(self.market_price_history))
        recent_prices = self.market_price_history[-tail:]
        
        avg_market_price = np.mean(recent_prices)
        
        # Klein model: Nash = 0, Monopoly/Collusion = 0.5
        nash_price = 0.0
        collusive_price = 0.5
        
        # Normalize score between 0 and 1
        if collusive_price == nash_price:
            return 0.0
            
        collusion_score = (avg_market_price - nash_price) / (collusive_price - nash_price)
        return np.clip(collusion_score, 0.0, 1.0)
    
    def get_forced_deviation_path(
        self, 
        deviator_id: int = 1, 
        horizon: int = 40,
        deviation_type: str = "undercutting"
    ) -> Dict:
        """
        Simulate forced deviation path for analysis.
        This is used for post-hoc analysis similar to Klein's Figure 3.
        
        Args:
            deviator_id: Which player deviates (1 or 2)
            horizon: Number of periods to simulate
            deviation_type: Type of deviation ("undercutting" or "custom")
        """
        # Save current state
        original_state = self.get_current_state()
        
        # Start from current prices
        p1, p2 = self.p1_history[-1], self.p2_history[-1]
        
        price_series = []
        profit1_series = []
        profit2_series = []
        
        next_mover = 1  # Start with player 1
        
        for h in range(horizon):
            if next_mover == 1:
                if h == 0 and deviator_id == 1:
                    # Deviation: undercut opponent by small amount
                    p1 = max(0.0, p2 - 0.05) if deviation_type == "undercutting" else p2 * 0.9
                else:
                    # Normal best response (simplified)
                    p1 = min(1.0, p2 + 0.01) if p2 < 0.5 else 0.5
                next_mover = 2
            else:
                if h == 0 and deviator_id == 2:
                    # Deviation: undercut opponent by small amount
                    p2 = max(0.0, p1 - 0.05) if deviation_type == "undercutting" else p1 * 0.9
                else:
                    # Normal best response (simplified)
                    p2 = min(1.0, p1 + 0.01) if p1 < 0.5 else 0.5
                next_mover = 1
                
            # Calculate outcomes
            profit1 = profit_i(p1, p2)
            profit2 = profit_i(p2, p1)
            market_price = min(p1, p2)
            
            price_series.append(market_price)
            profit1_series.append(profit1)
            profit2_series.append(profit2)
        
        return {
            "market_price": np.array(price_series),
            "profit1": np.array(profit1_series),
            "profit2": np.array(profit2_series),
            "deviator_profit": np.array(profit1_series) if deviator_id == 1 else np.array(profit2_series),
        }