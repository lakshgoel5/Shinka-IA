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
    """Enhanced search strategy database for better exploration and exploitation."""

    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.initial_program = None
        self.best_score_history = []
        self.parent_usage_count = {}
        self.context_usage_count = {}
        self.stagnant_iterations = 0
        self.max_stagnant_iterations = 5

    def add(self, program: EvolvedProgram, iteration: Optional[int] = None, **kwargs) -> str:
        """Add a program to the database and track progress."""
        if iteration == 0 or program.iteration_found == 0:
            self.initial_program = program

        self.programs[program.id] = program

        # Track score history for stagnation detection
        score = program.metrics.get('combined_score', 0.0)
        if isinstance(score, (int, float)):
            self.best_score_history.append(float(score))
            
        # Update parent usage tracking
        if program.parent_id:
            self.parent_usage_count[program.parent_id] = self.parent_usage_count.get(program.parent_id, 0) + 1
            
        # Update context usage tracking
        if hasattr(program, 'other_context_ids') and program.other_context_ids:
            for ctx_id in program.other_context_ids:
                self.context_usage_count[ctx_id] = self.context_usage_count.get(ctx_id, 0) + 1

        if iteration is not None:
            self.last_iteration = max(self.last_iteration, iteration)

        if self.config.db_path:
            self._save_program(program)

        self._update_best_program(program)

        logger.debug(f"Added program {program.id} to the evolve database")
        return program.id

    def sample(
        self, num_context_programs: Optional[int] = 4, **kwargs
    ) -> Tuple[Dict[str, EvolvedProgram], Dict[str, List[EvolvedProgram]]]:
        """
        Adaptive parent and context selection based on population state and progress.
        """
        candidates = list(self.programs.values())
        
        if len(candidates) == 0:
            raise ValueError("No candidates available for sampling")

        # Check for stagnation and decide whether to apply divergence/refinement
        parent_label = ""
        context_label = ""
        
        # Detect stagnation - if no significant improvement in last 5 iterations
        if len(self.best_score_history) >= 2:
            recent_improvement = self.best_score_history[-1] - self.best_score_history[-2]
            if recent_improvement <= 0.0001:  # Less than 0.01% improvement
                self.stagnant_iterations += 1
            else:
                self.stagnant_iterations = 0
                
        # Apply diversification strategy when stagnating
        if self.stagnant_iterations >= self.max_stagnant_iterations:
            # Strategy: If we're stuck, try divergence or refinement based on parent usage
            if len(self.parent_usage_count) > 0:
                # Find least used parent to try something different
                least_used_parent_id = min(self.parent_usage_count.keys(), 
                                         key=lambda x: self.parent_usage_count[x])
                
                # Decide between divergence (try new approach) or refinement (improve current)
                if self.parent_usage_count[least_used_parent_id] >= 3:
                    # Refine the approach since it's been used enough times
                    parent_label = self.REFINE_LABEL
                else:
                    # Diverge to explore new directions
                    parent_label = self.DIVERGE_LABEL
            else:
                # No clear parent usage data, default to divergence
                parent_label = self.DIVERGE_LABEL

        # Select parent based on our strategy
        if parent_label == self.DIVERGE_LABEL or parent_label == self.REFINE_LABEL:
            # For divergence/refinement, we'll just use the selected program as parent
            # Return empty list for context since we want to isolate the effect
            parent = self.get_program_by_id(least_used_parent_id) if 'least_used_parent_id' in locals() else self.rng.choice(candidates)
        else:
            # Normal selection with bias towards diverse and recent high-scoring programs
            parent_candidates = []
            
            # Prefer recent high-scoring candidates
            recent_high_scores = [
                p for p in candidates 
                if p.iteration_found >= self.last_iteration - 3 and 
                   p.metrics.get('combined_score', 0.0) > 0.001
            ]
            
            if recent_high_scores:
                parent_candidates.extend(recent_high_scores)
                
            # Also include diverse candidates (less frequently used parents)
            diverse_candidates = [
                p for p in candidates 
                if p.parent_id and self.parent_usage_count.get(p.parent_id, 0) <= 2
            ]
            
            if diverse_candidates:
                parent_candidates.extend(diverse_candidates)
                
            # Fill up with random candidates if needed
            if not parent_candidates:
                parent_candidates = candidates
                
            parent = self.rng.choice(parent_candidates)

        # Select context programs
        # Most effective: mix of recent/high scoring and diverse candidates
        context_candidates = []
        
        # High scoring recent programs
        high_scoring_recent = [
            p for p in candidates 
            if p.iteration_found >= self.last_iteration - 2 and 
               p.metrics.get('combined_score', 0.0) > 0.001
        ]
        
        if high_scoring_recent and len(high_scoring_recent) >= 2:
            context_candidates.extend(high_scoring_recent[:2])
        
        # Diverse candidates with infrequent parents
        diverse_candidates = [
            p for p in candidates 
            if p.parent_id and self.parent_usage_count.get(p.parent_id, 0) <= 2 and 
               p.id != parent.id
        ]
        
        if diverse_candidates and len(context_candidates) < num_context_programs:
            context_candidates.extend(diverse_candidates[:num_context_programs - len(context_candidates)])
            
        # Fill remaining slots with random candidates ensuring no duplicates
        remaining_slots = num_context_programs - len(context_candidates)
        if remaining_slots > 0:
            available_candidates = [p for p in candidates if p.id != parent.id and p.id not in [c.id for c in context_candidates]]
            if available_candidates:
                context_candidates.extend(self.rng.sample(available_candidates, min(remaining_slots, len(available_candidates))))
        
        # Ensure no duplication in context
        seen_ids = {parent.id}
        filtered_context = []
        for c in context_candidates:
            if c.id not in seen_ids:
                filtered_context.append(c)
                seen_ids.add(c.id)
                if len(filtered_context) == num_context_programs:
                    break
                    
        context_programs = filtered_context[:num_context_programs]

        parent_dict = {parent_label: parent}
        context_programs_dict = {context_label: context_programs}

        return parent_dict, context_programs_dict

    def get_program_by_id(self, program_id: str) -> Optional[EvolvedProgram]:
        """Helper to retrieve program by ID."""
        return self.programs.get(program_id)
# EVOLVE-BLOCK-END