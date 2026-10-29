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
        self.score_threshold = 0.0001  # Minimum improvement threshold (0.01% or 0.0001)
        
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
                if improvement <= self.score_threshold:  # Less than threshold improvement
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
        if self.stagnant_iterations >= 5:  # After 5 iterations with no improvement
            # Look for opportunities to diversify the search
            # First, prefer exploring programs that are less frequently used as parents
            parent_candidates = []
            for program in candidates:
                usage_count = self.parent_usage_count.get(program.id, 0)
                if usage_count < 3:  # Less frequently used parents
                    parent_candidates.append(program)
            
            # If we have candidates with low parent usage, prioritize those
            if parent_candidates:
                # Prefer the highest scoring of these low-usage candidates
                parent = max(parent_candidates, key=lambda p: p.metrics.get('combined_score', 0.0))
            else:
                # Fallback to any good candidate with low parent usage
                low_usage_candidates = [p for p in candidates if self.parent_usage_count.get(p.id, 0) < 2]
                if low_usage_candidates:
                    parent = max(low_usage_candidates, key=lambda p: p.metrics.get('combined_score', 0.0))
                else:
                    parent = self.rng.choice(candidates)
                
            # Decide on label application to help break stagnation
            # Only apply labels in specific circumstances to avoid overuse
            parent_label = ""
            if self.stagnant_iterations >= 10:  # Stronger stagnation signal
                # Try DIVERGE label if parent has been refined too many times
                parent_refine_count = self.label_usage_count["refine"].get(parent.id, 0)
                if parent_refine_count > 2 and parent_refine_count < 10:
                    parent_label = self.DIVERGE_LABEL
                elif parent_refine_count >= 10:
                    # If parent has been heavily refined, use REFINEMENT on a different program
                    alt_parent = self.rng.choice([p for p in candidates if p.id != parent.id])
                    parent_label = self.REFINE_LABEL
                    parent = alt_parent
                else:
                    parent_label = self.REFINE_LABEL
                    # Add a bit of randomness to ensure we don't get stuck
            
            parent_dict = {parent_label: parent}
        else:
            # Normal selection: bias toward high-performing but diverse candidates
            # Weight toward recent high scores but avoid overly repetitive selection
            high_scores = [(p, p.metrics.get('combined_score', 0.0)) for p in candidates if p.metrics.get('combined_score', 0.0) > 0.0]
            if high_scores and len(high_scores) >= 2 and self.rng.random() < 0.7:  # 70% chance to explore high-scoring with some randomness
                # Sort by score descending and pick top few
                sorted_high = sorted(high_scores, key=lambda x: x[1], reverse=True)
                # Pick among top 3 with some randomness for diversity
                top_3 = sorted_high[:3]
                parent = self.rng.choice(top_3)[0]
            else:
                parent = self.rng.choice(candidates)
            
            parent_dict = {"": parent}
            
        # Determine context selection - ensure we mix different quality contexts
        context_pool = [p for p in candidates if p.id != parent.id]
        
        # Build diverse context that shows both high and potentially useful low-scoring approaches
        context_candidates = []
        
        # Always include high-performing programs if available (even if slightly repeated)
        high_perf = [p for p in context_pool if p.metrics.get('combined_score', 0.0) > 0.001]
        if high_perf and len(context_candidates) < num_context_programs:
            selected = self.rng.choice(high_perf)
            if selected not in context_candidates:
                context_candidates.append(selected)
        
        # Add a few more programs based on diversity criteria
        if len(context_candidates) < num_context_programs:
            # Try to find programs that are underrepresented in our current context pool  
            diverse_candidates = [p for p in context_pool if p.id not in [c.id for c in context_candidates]]
            if diverse_candidates:
                extra = self.rng.sample(diverse_candidates, min(num_context_programs - len(context_candidates), len(diverse_candidates)))
                context_candidates.extend(extra)
        
        # Final fallback if not enough context candidates
        while len(context_candidates) < num_context_programs and context_pool:
            missing = num_context_programs - len(context_candidates)
            if missing > 0:
                add_more = self.rng.sample(context_pool, min(missing, len(context_pool)))
                for item in add_more:
                    if item not in context_candidates:
                        context_candidates.append(item)
        
        # Ensure at least some variety in our context
        context_programs_dict = {"": context_candidates}

        return parent_dict, context_programs_dict


# EVOLVE-BLOCK-END