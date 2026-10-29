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
    """Simplified search strategy focusing on diversity and breakout from stagnation."""

    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.initial_program = None
        self.best_score_history = []
        self.parent_usage_count = {}
        self.stagnant_iterations = 0
        self.improvement_threshold = 0.0001  # 0.01% improvement threshold
        
    def add(self, program: EvolvedProgram, iteration: Optional[int] = None, **kwargs) -> str:
        """Add a program to the database and track progress."""
        if iteration == 0 or program.iteration_found == 0:
            self.initial_program = program

        self.programs[program.id] = program

        # Update search state tracking
        if iteration is not None:
            self.last_iteration = max(self.last_iteration, iteration)
            
            # Track score history for stagnation detection
            score = program.metrics.get('combined_score', 0.0)
            if isinstance(score, (int, float)):
                self.best_score_history.append(float(score))
            
            # Check for stagnation
            if len(self.best_score_history) >= 2:
                prev_score = self.best_score_history[-2]
                current_score = self.best_score_history[-1]
                improvement = current_score - prev_score
                if improvement <= self.improvement_threshold:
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
        Simple adaptive selection focused on breaking stagnation and maintaining diversity.
        """
        candidates = list(self.programs.values())
        
        if len(candidates) == 0:
            raise ValueError("No candidates available for sampling")
        
        # Simple parent selection based on recent success and diversity
        parent = None
        parent_label = ""
        
        # If we're stuck in stagnation, try to break out
        if self.stagnant_iterations >= 5:
            # Look for programs that haven't been used as parents recently
            # Prefer programs that are high scoring but not overused
            potential_parents = []
            for program in candidates:
                usage_count = self.parent_usage_count.get(program.id, 0)
                score = program.metrics.get('combined_score', 0.0)
                # Include high scoring programs that haven't been used too much
                if score > 0.001 and usage_count <= 2:
                    potential_parents.append(program)
            
            # If we find such programs, use one of them
            if potential_parents:
                parent = random.choice(potential_parents)
                # If we've been stagnant for a long time, try divergence/refinement
                if self.stagnant_iterations >= 10:
                    # Simple strategy: alternate between trying new directions and refining
                    # but only apply label if we haven't applied it recently to this parent
                    parent_usage = self.parent_usage_count.get(parent.id, 0)
                    if parent_usage > 3 and self.stagnant_iterations % 3 == 0:
                        # Occasionally apply divergence to break cycles
                        parent_label = self.DIVERGE_LABEL
            else:
                # Fallback to any good performer if we can't find diverse options
                high_performers = [p for p in candidates if p.metrics.get('combined_score', 0.0) > 0.001]
                parent = random.choice(high_performers) if high_performers else random.choice(candidates)
        else:
            # Normal selection: bias toward recent high performers but maintain some exploration
            recent_high_performers = [
                p for p in candidates 
                if p.iteration_found >= self.last_iteration - 3 and 
                   p.metrics.get('combined_score', 0.0) > 0.001
            ]
            
            if recent_high_performers and random.random() < 0.6:  # 60% chance to use recent high performer
                parent = random.choice(recent_high_performers)
            else:
                # Otherwise choose randomly but favor programs not used as parents too often
                candidates_for_selection = []
                for p in candidates:
                    usage_count = self.parent_usage_count.get(p.id, 0)
                    # Avoid very overused parents, but still consider them occasionally
                    if usage_count <= 3:
                        candidates_for_selection.append(p)
                
                parent = random.choice(candidates_for_selection) if candidates_for_selection else random.choice(candidates)
        
        # Select context programs - always aim for some diversity
        context_candidates = []
        
        # Add some high-performing programs as context
        high_scoring = [p for p in candidates if p.metrics.get('combined_score', 0.0) > 0.001 and p.id != parent.id]
        if high_scoring:
            # Take one of the best high scorers
            best_high = max(high_scoring, key=lambda p: p.metrics.get('combined_score', 0.0))
            context_candidates.append(best_high)
        
        # Add additional diverse context, avoiding repeated selections
        available_context = [p for p in candidates if p.id != parent.id and p.id not in [c.id for c in context_candidates]]
        
        # Add some random programs to maintain diversity
        remaining_needed = max(0, num_context_programs - len(context_candidates))
        if remaining_needed > 0 and available_context:
            # Add a couple more context programs, mixing quality and diversity
            additional = random.sample(available_context, min(remaining_needed, len(available_context)))
            context_candidates.extend(additional)
        
        # If still not enough, fill with whatever is left
        if len(context_candidates) < num_context_programs:
            available = [p for p in candidates if p.id != parent.id and p.id not in [c.id for c in context_candidates]]
            if available:
                more = random.sample(available, min(num_context_programs - len(context_candidates), len(available)))
                context_candidates.extend(more)
        
        parent_dict = {parent_label: parent}
        context_programs_dict = {"": context_candidates}

        return parent_dict, context_programs_dict


# EVOLVE-BLOCK-END