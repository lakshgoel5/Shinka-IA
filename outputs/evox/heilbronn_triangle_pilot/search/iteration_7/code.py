# EVOLVE-BLOCK-START
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random

from skydiscover.optimize.config import DatabaseConfig
from skydiscover.optimize.search.base_database import Program, ProgramDatabase

logger = logging.getLogger(__name__)


@dataclass
class EvolvedProgram(Program):
    """Program for the evolved database."""


class EvolvedProgramDatabase(ProgramDatabase):
    """Improved search strategy focused on breaking stagnation and leveraging population diversity."""

    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.initial_program = None
        self.iteration_history = []
        self.parent_usage_count = {}
        self.best_score_history = []
        self.stagnant_iterations = 0
        self.min_improvement = 0.0001  # 0.01% threshold
        self.breakout_threshold = 10  # Iterations before attempting breakout
        self.score_distribution = {"low": 0, "mid": 0, "high": 0}
        
    def add(self, program: EvolvedProgram, iteration: Optional[int] = None, **kwargs) -> str:
        """Add a program to the database and track search state."""
        if iteration == 0 or program.iteration_found == 0:
            self.initial_program = program

        self.programs[program.id] = program

        # Update search state tracking
        if iteration is not None:
            self.last_iteration = max(self.last_iteration, iteration)
            
            # Track score history
            score = program.metrics.get('combined_score', 0.0)
            if isinstance(score, (int, float)):
                self.iteration_history.append(float(score))
                self.best_score_history.append(max(self.best_score_history + [float(score)]))
                
                # Update score distribution based on current population
                if score >= 0.1906:
                    self.score_distribution["high"] += 1
                elif score >= 0.0000:
                    self.score_distribution["mid"] += 1
                else:
                    self.score_distribution["low"] += 1
            
            # Check for stagnation with proper threshold
            if len(self.iteration_history) >= 2:
                prev_score = self.iteration_history[-2]
                current_score = self.iteration_history[-1]
                improvement = current_score - prev_score
                if improvement <= self.min_improvement:
                    self.stagnant_iterations += 1
                else:
                    self.stagnant_iterations = 0
            
            # Track parent usage
            if program.parent_id:
                self.parent_usage_count[program.parent_id] = self.parent_usage_count.get(program.parent_id, 0) + 1

        if self.config.db_path:
            self._save_program(program)

        self._update_best_program(program)

        logger.debug(f"Added program {program.id} to the evolve database")
        return program.id

    def sample(
        self, num_context_programs: Optional[int] = 4, **kwargs
    ) -> Tuple[Dict[str, EvolvedProgram], Dict[str, List[EvolvedProgram]]]:
        """
        Adaptive parent and context selection to break stagnation.
        """
        candidates = list(self.programs.values())
        
        if len(candidates) == 0:
            raise ValueError("No candidates available for sampling")
            
        # Determine parent selection strategy
        parent = None
        parent_label = ""
        
        # If we're in serious stagnation, aggressively break out
        if self.stagnant_iterations >= self.breakout_threshold:
            # Find programs with low parent usage to encourage diversity
            low_usage_candidates = [
                p for p in candidates 
                if self.parent_usage_count.get(p.id, 0) <= 1
            ]
            
            # Try to find the best high-scoring candidates with low usage
            high_scoring_low_usage = [
                p for p in low_usage_candidates 
                if p.metrics.get('combined_score', 0.0) > 0.001
            ]
            
            if high_scoring_low_usage:
                # Pick the best one among low-usage high scorers
                parent = max(high_scoring_low_usage, key=lambda p: p.metrics.get('combined_score', 0.0))
                # Apply divergence label since we're breaking from stagnation
                parent_label = self.DIVERGE_LABEL
            elif low_usage_candidates:
                # Fallback to any low-usage program
                parent = random.choice(low_usage_candidates)
                parent_label = self.DIVERGE_LABEL
            else:
                # Last resort fallback
                parent = random.choice(candidates)
        else:
            # Normal selection - prioritize diversity but still favor quality
            # Select a high performer OR a program that hasn't been overused
            high_performers = [
                p for p in candidates 
                if p.metrics.get('combined_score', 0.0) > 0.001
            ]
            
            # Use simple probability: 70% chance for high performers, 30% for diverse selection
            if high_performers and random.random() < 0.7:
                # Select from high performers
                parent = random.choice(high_performers)
            else:
                # Select from programs with low parent usage
                low_usage_candidates = [
                    p for p in candidates 
                    if self.parent_usage_count.get(p.id, 0) <= 2
                ]
                if low_usage_candidates:
                    parent = random.choice(low_usage_candidates)
                else:
                    # Fallback to any candidate
                    parent = random.choice(candidates)
        
        # Build diverse context
        context_candidates = []
        
        # Add high scoring context - but only if there are enough good candidates
        high_scoring = [
            p for p in candidates 
            if p.metrics.get('combined_score', 0.0) > 0.001 and p.id != parent.id
        ]
        
        if high_scoring and len(context_candidates) < num_context_programs:
            # Include one of the best high scorers for reference
            best_high = max(high_scoring, key=lambda p: p.metrics.get('combined_score', 0.0))
            context_candidates.append(best_high)
        
        # Add diverse context - avoid overused parents but include some variety
        available_context = [
            p for p in candidates 
            if p.id != parent.id and p.id not in [c.id for c in context_candidates]
        ]
        
        # Fill remaining spots with diverse candidates
        remaining_slots = num_context_programs - len(context_candidates)
        if remaining_slots > 0 and available_context:
            # Prefer candidates with low usage to maintain diversity
            low_usage_context = [
                p for p in available_context 
                if self.parent_usage_count.get(p.id, 0) <= 2
            ]
            
            # Sample from low usage candidates if possible, otherwise use any
            context_pool = low_usage_context if low_usage_context else available_context
            selected = random.sample(
                context_pool, 
                min(remaining_slots, len(context_pool))
            )
            context_candidates.extend(selected)
        
        # If still not enough context, add anything available
        if len(context_candidates) < num_context_programs and available_context:
            needed = num_context_programs - len(context_candidates)
            missing = random.sample(
                available_context, 
                min(needed, len(available_context))
            )
            context_candidates.extend(missing)
        
        # Ensure we have exactly the right number
        context_candidates = context_candidates[:num_context_programs]
        
        parent_dict = {parent_label: parent}
        context_programs_dict = {"": context_candidates}

        return parent_dict, context_programs_dict


# EVOLVE-BLOCK-END