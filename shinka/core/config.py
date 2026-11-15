from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from shinka.llm import BanditBase
from shinka.defaults import (
    DEFAULT_TASK_SYS_MSG,
    default_llm_dynamic_selection_kwargs,
    default_llm_kwargs,
    default_llm_models,
    default_patch_type_probs,
    default_patch_types,
    default_prompt_patch_type_probs,
    default_prompt_patch_types,
)

FOLDER_PREFIX = "gen"


@dataclass
class EvolutionConfig:
    task_sys_msg: Optional[str] = DEFAULT_TASK_SYS_MSG
    patch_types: List[str] = field(default_factory=default_patch_types)
    patch_type_probs: List[float] = field(default_factory=default_patch_type_probs)
    num_generations: int = 50
    max_patch_resamples: int = 3
    max_patch_attempts: int = 1
    job_type: str = "local"
    language: str = "python"
    llm_models: List[str] = field(default_factory=default_llm_models)
    llm_dynamic_selection: Optional[Union[str, BanditBase]] = "ucb"
    llm_dynamic_selection_kwargs: dict = field(
        default_factory=default_llm_dynamic_selection_kwargs
    )
    llm_kwargs: dict = field(default_factory=default_llm_kwargs)
    meta_rec_interval: Optional[int] = 10
    meta_llm_models: Optional[List[str]] = None
    meta_llm_kwargs: dict = field(default_factory=lambda: {})
    meta_max_recommendations: int = 5
    sample_single_meta_rec: bool = True
    embedding_model: Optional[str] = "text-embedding-3-small"
    init_program_path: Optional[str] = "initial.py"
    results_dir: Optional[str] = None

    # Optional W&B logging is additive to the existing database/WebUI logging.
    enable_wandb_logging: bool = False
    wandb_project: Optional[str] = "shinka-evolve"
    wandb_entity: Optional[str] = None
    wandb_group: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_mode: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    wandb_notes: Optional[str] = None
    wandb_dir: Optional[str] = None
    wandb_run_id: Optional[str] = None
    wandb_resume: str = "allow"
    wandb_config: Dict[str, Any] = field(default_factory=dict)

    max_novelty_attempts: int = 3
    code_embed_sim_threshold: float = 0.99
    novelty_llm_models: Optional[List[str]] = None
    novelty_llm_kwargs: dict = field(default_factory=lambda: {})
    use_text_feedback: bool = False
    max_api_costs: Optional[float] = None
    inspiration_sort_order: str = "ascending"

    # Prompt budgeting experiment (shinka/core/prompt_budget.py). Off by default.
    # Keeps the input under ``prompt_budget_max_input_tokens`` by dropping the least
    # valuable prompt sections first (old inspirations -> compact inspirations ->
    # feedback only -> bare minimum -> truncated program).
    prompt_budget_enabled: bool = False
    prompt_budget_max_input_tokens: int = 13384  # 16384 context - 3000 for the reply
    prompt_budget_chars_per_token: float = 2.6  # conservative for Qwen on code
    prompt_budget_min_history_keep: int = 1  # newest inspirations kept by level 1
    prompt_budget_tokenizer: Optional[str] = None  # HF tokenizer path for exact counts
    # Full rewrites, crossovers and fixes reply with a whole program: reserve room
    # for it (~1.1 x the parent's tokens + 800) instead of the fixed 3000 tokens.
    prompt_budget_rewrite_reserve: bool = False
    # Reply room the input budget was sized for (context = input budget + this).
    prompt_budget_reply_tokens: int = 3000
    # Complementary crossover (shinka/core/complementary.py, next_ideas.md idea 3).
    # Off by default. Partner = program maximising mean_i max(A_i, B_i); without
    # such a partner (e.g. single-instance tasks) crossover runs as before.
    complementary_crossover_enabled: bool = False
    complementary_cross_prob: float = 0.25  # crossover rate when a partner exists
    complementary_min_rel_gain: float = 0.005  # portfolio gain needed for a partner
    complementary_max_specialists: int = 10
    # Gap-guided operator choice (shinka/core/gap_controller.py, idea 4).
    # Needs the per-instance archive of idea 3 (enabled together).
    gap_guided_enabled: bool = False
    gap_threshold: float = 0.01  # relative portfolio gap for "complement" mode
    gap_stall_window: int = 40  # evaluations without a record before "explore"
    gap_complement_cross_prob: float = 0.35
    gap_explore_prob: float = 0.5  # family_rewrite (or full) rate in "explore"
    # "threshold" = idea 4 modes; "smooth" = cross_prob = max(base,
    # gap_cross_max * gap / (gap + gap_half)) whenever a partner exists, no explore.
    gap_rate_mode: str = "threshold"
    gap_explore_enabled: bool = True
    gap_cross_max: float = 0.5
    gap_half: float = 0.01
    # Ablation: keep every rate decision, but cross with a random archive program
    # instead of the complementary partner (same draws, different partner).
    complementary_random_partner: bool = False
    # Pre-flight gate (shinka/core/preflight.py, next_ideas.md idea 1). Off by default.
    # Static checks on each applied patch before it is evaluated; on failure the
    # model is shown the errors and asked to repair (extra LLM calls, no eval).
    preflight_enabled: bool = False
    preflight_max_repairs: int = 2  # repair turns per patch before giving up on it
    preflight_evaluator_path: Optional[str] = None  # derives the interface contract
    preflight_allowed_modules: List[str] = field(
        default_factory=lambda: ["numpy", "scipy", "pandas", "networkx"]
    )
    preflight_check_duplicates: bool = True
    # Repair full / cross / fix replies with SEARCH/REPLACE edits in a short fresh
    # context instead of asking for the whole program again in the long one.
    preflight_diff_repairs: bool = False
    # Accept imports that resolve in the runner's own interpreter (same venv as the
    # evaluator), not only the listed modules.
    preflight_allow_installed: bool = True
    enable_controlled_oversubscription: bool = False
    proposal_target_mode: str = "adaptive"
    proposal_target_min_samples: int = 5
    proposal_target_ratio_cap: float = 2.0
    proposal_buffer_max: int = 2
    proposal_target_hard_cap: Optional[int] = None
    proposal_target_ewma_alpha: float = 0.3

    # Meta-prompt evolution settings.
    evolve_prompts: bool = False
    prompt_patch_types: List[str] = field(default_factory=default_prompt_patch_types)
    prompt_patch_type_probs: List[float] = field(
        default_factory=default_prompt_patch_type_probs
    )
    prompt_evolution_interval: Optional[int] = None
    prompt_archive_size: int = 10
    prompt_llm_models: Optional[List[str]] = None
    prompt_llm_kwargs: dict = field(default_factory=lambda: {})
    prompt_ucb_exploration_constant: float = 1.0
    prompt_epsilon: float = 0.1
    prompt_evo_top_k_programs: int = 3
    prompt_percentile_recompute_interval: int = 20
