# EVOLVE-BLOCK-START
import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from skydiscover.optimize.config import DatabaseConfig
from skydiscover.optimize.search.base_database import Program, ProgramDatabase

logger = logging.getLogger(__name__)


@dataclass
class EvolvedProgram(Program):
    """Program for the evolved database."""


class EvolvedProgramDatabase(ProgramDatabase):
    """Improved search strategy database with adaptive sampling and stagnation handling."""

    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.initial_program = None
        self.best_score_history = []
        self.parent_usage_count = {}
        self.context_usage_count = {}
        self.iteration_without_improvement = 0
        self.last_best_score = 0.0

    def add(self, program: EvolvedProgram, iteration: Optional[int] = None, **kwargs) -> str:
        """Add a program to the database and track search state."""
        if iteration == 0 or program.iteration_found == 0:
            self.initial_program = program

        self.programs[program.id] = program

        # Track best score history for stagnation detection
        current_score = program.metrics.get('combined_score', 0.0)
        if isinstance(current_score, (int, float)):
            self.best_score_history.append(float(current_score))
            
            # Update iteration without improvement counter
            if current_score > self.last_best_score + 0.0001:  # 0.01% threshold
                self.iteration_without_improvement = 0
                self.last_best_score = current_score
            else:
                self.iteration_without_improvement += 1

        # Track parent usage
        if program.parent_id:
            self.parent_usage_count[program.parent_id] = self.parent_usage_count.get(program.parent_id, 0) + 1
            
        # Track context usage
        if program.other_context_ids:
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
        Adaptive sampling that considers search state and promotes diversity.
        """
        candidates = list(self.programs.values())
        
        if len(candidates) == 0:
            raise ValueError("No candidates available for sampling")

        # Check for stagnation and apply interventions
        parent_label = ""
        parent = None
        context_programs = []

        # Strategy 1: If we haven't improved in 3+ iterations, consider divergence/refinement
        if self.iteration_without_improvement >= 3 and len(candidates) > 1:
            # Get top performers (scores > 0.0001)
            top_candidates = [p for p in candidates if p.metrics.get('combined_score', 0.0) > 0.0001]
            
            if top_candidates:
                # Try to find a recently improved or high-performing program
                recent_top = [p for p in top_candidates if p.iteration_found >= self.last_iteration - 5]
                
                if recent_top:
                    # Prefer recent high performers with diverse backgrounds
                    parent = self._select_parent_with_diversity(recent_top)
                    
                    # Apply refinement if parent was recently improved
                    if parent.iteration_found >= self.last_iteration - 3:
                        parent_label = self.REFINE_LABEL
                    else:
                        parent_label = self.DIVERGE_LABEL
                else:
                    # Fallback to highest scoring
                    parent = self._select_parent_with_diversity(top_candidates)
                    
                    if parent.metrics.get('combined_score', 0.0) > 0.0035:  # Above median
                        parent_label = self.REFINE_LABEL
                    else:
                        parent_label = self.DIVERGE_LABEL
            else:
                # No good candidates, fallback to diverse sampling
                parent = self._select_diverse_parent(candidates)
                parent_label = self.DIVERGE_LABEL
        else:
            # Normal sampling - prefer newer programs with good scores
            parent = self._select_adaptive_parent(candidates)

        # Select context programs
        if parent_label == self.DIVERGE_LABEL:
            # For divergence, use diverse parents and contexts from different directions
            context_pool = [p for p in candidates if p.id != parent.id and p.metrics.get('combined_score', 0.0) > 0.0001]
            if len(context_pool) < num_context_programs:
                # Add some from lower-scoring programs for contrast
                context_pool.extend([p for p in candidates if p.id != parent.id][:num_context_programs - len(context_pool)])
            
            context_pool = self._remove_highly_used_contexts(context_pool)
            context_programs = self._select_diverse_contexts(context_pool, num_context_programs)
        elif parent_label == self.REFINE_LABEL:
            # For refinement, use similar programs with successful parents
            parent_candidates = [p for p in candidates if p.parent_id == parent.id]
            if parent_candidates:
                context_programs = self._select_recent_contexts(parent_candidates, num_context_programs)
            else:
                context_programs = self._select_diverse_contexts(candidates, num_context_programs)
        else:
            # Regular sampling with diversity checks
            context_programs = self._select_diverse_contexts(candidates, num_context_programs)

        # Ensure we have the right number of context programs
        context_programs = context_programs[:num_context_programs]
        
        # Pad if necessary
        if len(context_programs) < num_context_programs:
            available = [p for p in candidates if p.id not in [c.id for c in context_programs] and p.id != parent.id]
            self.rng.shuffle(available)
            context_programs.extend(available[:num_context_programs - len(context_programs)])

        parent_dict = {parent_label: parent}
        context_programs_dict = {"": context_programs}

        return parent_dict, context_programs_dict

    def _select_adaptive_parent(self, candidates: List[EvolvedProgram]) -> EvolvedProgram:
        """Select parent using adaptive logic based on performance and diversity."""
        # Prioritize candidates with recent improvements
        recent_candidates = [p for p in candidates if p.iteration_found >= self.last_iteration - 5]
        
        if recent_candidates:
            # Weight by score and recency
            scored_candidates = []
            for p in recent_candidates:
                score = p.metrics.get('combined_score', 0.0)
                if isinstance(score, (int, float)) and score > 0.0:
                    recency_bonus = max(0, 10 - (self.last_iteration - p.iteration_found))
                    weighted_score = score * (1 + recency_bonus / 100.0)
                    scored_candidates.append((weighted_score, p))
            
            if scored_candidates:
                scored_candidates.sort(key=lambda x: x[0], reverse=True)
                return scored_candidates[0][1]
        
        # Fallback to general selection with diversity consideration
        return self._select_diverse_parent(candidates)

    def _select_diverse_parent(self, candidates: List[EvolvedProgram]) -> EvolvedProgram:
        """Select parent that minimizes parent usage patterns."""
        # Prefer candidates that haven't been selected as parents too frequently
        filtered_candidates = [p for p in candidates if p.id not in self.parent_usage_count or self.parent_usage_count[p.id] < 3]
        
        if not filtered_candidates:
            filtered_candidates = candidates
        
        # Sort by score with randomness for diversity
        scored_candidates = []
        for p in filtered_candidates:
            score = p.metrics.get('combined_score', 0.0)
            if isinstance(score, (int, float)):
                # Add randomness to break ties
                noise = self.rng.random() * 0.0001
                scored_candidates.append((score + noise, p))
        
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        return scored_candidates[0][1] if scored_candidates else candidates[0]

    def _remove_highly_used_contexts(self, candidates: List[EvolvedProgram]) -> List[EvolvedProgram]:
        """Filter out context programs that have been used too frequently."""
        threshold = max(3, len(self.context_usage_count) // 3) if self.context_usage_count else 1
        return [p for p in candidates if self.context_usage_count.get(p.id, 0) < threshold]

    def _select_diverse_contexts(self, candidates: List[EvolvedProgram], num_context: int) -> List[EvolvedProgram]:
        """Select diverse context programs avoiding heavily used ones."""
        # Remove highly used contexts
        filtered_candidates = self._remove_highly_used_contexts(candidates)
        
        # Shuffle for randomness
        self.rng.shuffle(filtered_candidates)
        
        # Sort by score to prioritize good contexts
        scored_candidates = [(p.metrics.get('combined_score', 0.0), p) for p in filtered_candidates]
        scored_candidates = [p for s, p in sorted(scored_candidates, key=lambda x: x[0], reverse=True)]
        
        return scored_candidates[:num_context]

    def _select_recent_contexts(self, candidates: List[EvolvedProgram], num_context: int) -> List[EvolvedProgram]:
        """Select contexts from recent generations."""
        recent_candidates = [p for p in candidates if p.iteration_found >= self.last_iteration - 4]
        if len(recent_candidates) >= num_context:
            return recent_candidates[:num_context]
        
        # Fill remaining with diverse selection
        remaining = num_context - len(recent_candidates)
        others = [p for p in candidates if p.id not in [c.id for c in recent_candidates]]
        self.rng.shuffle(others)
        return recent_candidates + others[:remaining]

    def _select_parent_with_diversity(self, candidates: List[EvolvedProgram]) -> EvolvedProgram:
        """Select parent considering both performance and diversity."""
        # Score based on performance and inverse usage frequency
        scored_candidates = []
        max_usage = max(self.parent_usage_count.values()) if self.parent_usage_count else 1
        
        for p in candidates:
            score = p.metrics.get('combined_score', 0.0)
            if isinstance(score, (int, float)):
                # Lower usage gets bonus
                usage_factor = 1.0 + (max_usage - self.parent_usage_count.get(p.id, 0)) / max(max_usage, 1)
                weighted_score = score * usage_factor
                scored_candidates.append((weighted_score, p))
        
        if scored_candidates:
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            return scored_candidates[0][1]
        
        return candidates[0]


# EVOLVE-BLOCK-END