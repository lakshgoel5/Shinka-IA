# EVOLVE-BLOCK-START
"""Static search strategy "valid_elite" (report item R6): used in place of EvoX's seed strategy.

  * parents and context programs are drawn ONLY from valid programs (combined_score > 0, no failed instances),
    so score-0 crashes never occupy prompt slots;
  * parent: rank-weighted (best gets the most mass) and discounted by how many children it already has;
  * context: the best other distinct programs;
  * exact-duplicate programs are not stored twice.
Combine with `--set search.switch_interval=100000` to keep EvoX's meta-evolution switched off.
"""
import logging
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from skydiscover.optimize.config import DatabaseConfig
from skydiscover.optimize.search.base_database import Program, ProgramDatabase

logger = logging.getLogger(__name__)


@dataclass
class EvolvedProgram(Program):
    """Program for the evolved database."""


def _valid(p) -> bool:
    m = p.metrics or {}
    return float(m.get("combined_score", 0.0) or 0.0) > 0.0 and float(m.get("n_failed", 0.0) or 0.0) == 0.0


class EvolvedProgramDatabase(ProgramDatabase):
    TAU = 3.0  # rank temperature: weight ~ exp(-rank / TAU)

    def __init__(self, name: str, config: DatabaseConfig):
        super().__init__(name, config)
        self.initial_program = None
        self._children = defaultdict(int)
        self._seen = {}

    def add(self, program: EvolvedProgram, iteration: Optional[int] = None, **kwargs) -> str:
        if iteration == 0 or program.iteration_found == 0:
            self.initial_program = program
        if program.solution in self._seen and self._seen[program.solution] != program.id:
            return self._seen[program.solution]  # exact duplicate: keep the first copy
        self._seen[program.solution] = program.id
        self.programs[program.id] = program
        if program.parent_id:
            self._children[program.parent_id] += 1
        if iteration is not None:
            self.last_iteration = max(self.last_iteration, iteration)
        if self.config.db_path:
            self._save_program(program)
        self._update_best_program(program)
        return program.id

    def sample(self, num_context_programs: Optional[int] = 4, **kwargs) -> Tuple[Dict[str, EvolvedProgram], Dict[str, List[EvolvedProgram]]]:
        cands = list(self.programs.values())
        if not cands:
            raise ValueError("No candidates available for sampling")
        pool = [p for p in cands if _valid(p)]
        if not pool:  # nothing valid yet (e.g. a zero-score seed program on the math tasks): use everything
            pool = cands
        k = int(os.environ.get("AHD_NUM_CTX", num_context_programs or 0))
        pool.sort(key=lambda p: -float((p.metrics or {}).get("combined_score", 0.0) or 0.0))
        weights = [math.exp(-i / self.TAU) / (1.0 + 0.5 * self._children[p.id]) for i, p in enumerate(pool)]
        parent = self.rng.choices(pool, weights=weights, k=1)[0]
        examples = [p for p in pool if p.id != parent.id][:k]
        return {"": parent}, {"": examples}


# EVOLVE-BLOCK-END
