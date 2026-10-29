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
            
            # Check for stagnation
            if len(self.iteration_history) >= 2:
                prev_score = self.iteration_history[-2]
                current_score = self.iteration_history[-1]
                improvement = current_score - prev_score
                if improvement <= 0.0001:  # Less than 0.01% improvement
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
        Adaptive parent and context selection with stagnation detection.
        """
        candidates = list(self.programs.values())
        
        if len(candidates) == 0:
            raise ValueError("No candidates available for sampling")
            
        # Check if we're in a stagnant period
        if self.stagnant_iterations >= 10:  # After 10 iterations with no improvement
            # Look for programs that haven't been tried with labels recently
            most_used_parents = sorted(self.parent_usage_count.items(), key=lambda x: x[1], reverse=True)
            
            # Try finding a less-used parent or a divergent approach
            potential_parents = [p for p in candidates if p.id not in [pair[0] for pair in most_used_parents[:3]]]
            
            if potential_parents:
                # Select parent that hasn't been used heavily, or fall back to a random one
                parent = self.rng.choice(potential_parents)
                
                # Try DIVERGE label if this parent was recently tried with refine
                if (self.label_usage_count["refine"].get(parent.id, 0) > 2 and 
                    self.label_usage_count["diverge"].get(parent.id, 0) < 1):
                    # Apply divergence label to break out of stagnation
                    parent_dict = {self.DIVERGE_LABEL: parent}
                else:
                    parent_dict = {"": parent}
            else:
                parent = self.rng.choice(candidates)
                parent_dict = {"": parent}
        else:
            # Normal selection based on performance and diversity
            # Prioritize high-scoring programs but keep some diversity
            high_scoring = [p for p in candidates if p.metrics.get('combined_score', 0.0) > 0.001]
            
            if high_scoring and self.rng.random() < 0.3:  # 30% chance to try a high-scoring parent
                parent = self.rng.choice(high_scoring)
            else:
                parent = self.rng.choice(candidates)
            
            parent_dict = {"": parent}
            
        # Determine context selection
        context_pool = [p for p in candidates if p.id != parent.id]
        
        # Bias towards diverse programs but include some similar ones
        if len(context_pool) >= num_context_programs:
            # Get programs with high reuse counts (potential exploitative candidates)
            highly_reused = [p for p in context_pool if p.id in self.parent_usage_count and 
                           self.parent_usage_count[p.id] > 1]
            if len(highly_reused) > 1:
                # Include one high-reuse candidate for reference but vary others
                context_candidates = [self.rng.choice(highly_reused)]
                remaining = [p for p in context_pool if p.id not in [c.id for c in context_candidates]]
                if remaining:
                    context_candidates.extend(self.rng.sample(remaining, min(num_context_programs - 1, len(remaining))))
            else:
                context_candidates = self.rng.sample(context_pool, min(num_context_programs, len(context_pool)))
        else:
            context_candidates = context_pool
            
        context_programs_dict = {"": context_candidates}

        return parent_dict, context_programs_dict


# EVOLVE-BLOCK-END