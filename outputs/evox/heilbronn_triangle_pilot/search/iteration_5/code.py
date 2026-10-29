# EVOLVE-BLOCK-START
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

from skydiscover.optimize.config import DatabaseConfig
from skydiscover.optimize.search.base_database import Program, ProgramDatabase

logger = logging.getLogger(__name__)


@dataclass
class EvolvedProgram(Program):
    """Program for the evolved database."""


class EvolvedProgramDatabase(ProgramDatabase):
    """Improved search strategy database focused on breakout from stagnation."""

    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.initial_program = None
        self.iteration_history = []  # Track iterations and scores for stagnation detection
        self.parent_usage_count = {}  # Count how many times each parent was used
        self.label_usage_count = {"refine": {}, "diverge": {}}  # Track label usage per program
        self.best_score_history = []  # Track best score progression
        self.stagnant_iterations = 0  # Counter for consecutive iterations with no improvement
        self.min_improvement = 0.0001  # Minimum improvement threshold (0.01% or 0.0001)
        self.divergence_threshold = 3  # Iterations before considering divergence
        self.refinement_threshold = 5  # Iterations before considering refinement
        self.high_score_threshold = 0.1  # Threshold to consider a program as high performing
        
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
            self.iteration_history.append(score)
            self.best_score_history.append(max(self.best_score_history + [score]))
            
            # Check for stagnation with improved threshold logic
            if len(self.iteration_history) >= 2:
                prev_score = self.iteration_history[-2]
                current_score = self.iteration_history[-1]
                improvement = current_score - prev_score
                if improvement <= self.min_improvement:  # Less than threshold improvement
                    self.stagnant_iterations += 1
                else:
                    self.stagnant_iterations = 0
            
            # Track parent usage
            if program.parent_id:
                self.parent_usage_count[program.parent_id] = self.parent_usage_count.get(program.parent_id, 0) + 1
                
            # Track label usage if applicable
            if program.parent_info and program.parent_info[0]:  # Has a label
                label = program.parent_info[0]
                if label in self.label_usage_count:
                    self.label_usage_count[label][program.parent_id] = self.label_usage_count[label].get(program.parent_id, 0) + 1

        if self.config.db_path:
            self._save_program(program)

        self._update_best_program(program)

        logger.debug(f"Added program {program.id} to the evolve database")
        return program.id

    def sample(
        self, num_context_programs: Optional[int] = 4, **kwargs
    ) -> Tuple[Dict[str, EvolvedProgram], Dict[str, List[EvolvedProgram]]]:
        """
        Adaptive parent and context selection with stagnation detection and enhanced diversity.
        """
        candidates = list(self.programs.values())
        
        if len(candidates) == 0:
            raise ValueError("No candidates available for sampling")
            
        # Check if we're in a stagnant period
        if self.stagnant_iterations >= self.divergence_threshold:  # After 3 iterations with no improvement
            # Look for opportunities to diversify the search
            # 1. Prefer exploring programs that are less frequently used as parents
            # 2. Focus on high performing programs with lower usage counts
            
            # Find candidates with low parent usage count or not recently used
            low_usage_candidates = [p for p in candidates 
                                  if self.parent_usage_count.get(p.id, 0) < 2 or 
                                     (p.iteration_found < self.last_iteration - 2)]
            
            # If we have low usage candidates that are also high performing, prefer those
            high_low_usage = [p for p in low_usage_candidates 
                             if p.metrics.get('combined_score', 0.0) > self.high_score_threshold]
            
            if high_low_usage:
                # Prefer the highest scoring of these
                parent = max(high_low_usage, key=lambda p: p.metrics.get('combined_score', 0.0))
                parent_label = self.DIVERGE_LABEL
            elif low_usage_candidates:
                # Otherwise pick one of the low usage candidates
                parent = self.rng.choice(low_usage_candidates)
                parent_label = self.DIVERGE_LABEL
            else:
                # Fall back to regular selection with a strong divergence signal
                parent = self.rng.choice(candidates)
                parent_label = self.DIVERGE_LABEL
                
            parent_dict = {parent_label: parent}
        else:
            # Normal selection: bias toward high-performing but introduce some diversity
            # Use a weighted approach that still allows exploration
            
            # Get programs with recent good performance
            recent_candidates = [p for p in candidates if p.iteration_found >= self.last_iteration - 3]
            high_performers = [p for p in candidates if p.metrics.get('combined_score', 0.0) > self.high_score_threshold]
            
            # Mix: 60% chance to select from high performers, 30% from recent, 10% from anywhere
            if high_performers and self.rng.random() < 0.6:
                parent = self.rng.choice(high_performers)
            elif recent_candidates and self.rng.random() < 0.9:
                parent = self.rng.choice(recent_candidates)
            else:
                parent = self.rng.choice(candidates)
            
            parent_dict = {"": parent}
            
        # Determine context selection - ensure we mix different quality contexts
        context_pool = [p for p in candidates if p.id != parent.id]
        
        # Build diverse context that includes both high and varied programs
        context_candidates = []
        
        # Add high performing programs for reference (but only a few if we have many)
        high_perf = [p for p in context_pool if p.metrics.get('combined_score', 0.0) > self.high_score_threshold]
        if high_perf:
            # Add one from high performers if not already added
            selected_high = self.rng.choice(high_perf)
            if selected_high not in context_candidates:
                context_candidates.append(selected_high)
        
        # Add a few more diversified programs, but limit by usage and diversity
        remaining_slots = num_context_programs - len(context_candidates)
        if remaining_slots > 0:
            # Filter context pool to avoid overused programs
            diverse_pool = [p for p in context_pool 
                          if p.id not in [c.id for c in context_candidates]]
            
            # Limit by high usage to encourage diversity
            limited_pool = [p for p in diverse_pool if self.parent_usage_count.get(p.id, 0) < 2]
            limited_pool = limited_pool[:remaining_slots*2]  # Allow more candidates for selection
            
            # Select remaining contexts
            selected_remaining = self.rng.sample(limited_pool, 
                                               min(remaining_slots, len(limited_pool)))
            context_candidates.extend(selected_remaining)
        
        # Fallback to fill context slots if needed
        while len(context_candidates) < num_context_programs and context_pool:
            missing = num_context_programs - len(context_candidates)
            available = [p for p in context_pool if p.id not in [c.id for c in context_candidates]]
            if available:
                to_add = self.rng.sample(available, min(missing, len(available)))
                context_candidates.extend(to_add)
            else:
                break
                
        # Ensure at least some variety in our context
        context_programs_dict = {"": context_candidates}

        return parent_dict, context_programs_dict


# EVOLVE-BLOCK-END