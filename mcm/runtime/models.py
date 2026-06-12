"""Core Pydantic v2 data models shared across all agents and pipeline stages.

Design principle: immutable-by-default, versioned on disk, serialization
deterministic (sort_keys when dumping to jsonl).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def _now() -> datetime:
    """Timezone-aware UTC now. Replaces deprecated datetime.utcnow()."""
    return datetime.now(timezone.utc)


# ============================================================================
# Problem spec — parsed from competition problem PDF/txt
# ============================================================================


class ProblemType(str, Enum):
    OPTIMIZATION = "optimization"     # 优化 / 规划
    PREDICTION = "prediction"         # 预测 / 时间序列
    CLASSIFICATION = "classification"  # 分类 / 判别
    EVALUATION = "evaluation"         # 评价 / 决策
    SIMULATION = "simulation"         # 仿真
    MECHANISM = "mechanism"           # 机理 / 物理建模
    OTHER = "other"


class SubProblem(BaseModel):
    """A single sub-question in a CUMCM problem (often labeled 问题1, 问题2, ...)."""
    model_config = ConfigDict(frozen=True)

    id: str                                    # e.g. "Q1"
    statement: str                             # 原文
    problem_types: list[ProblemType]           # 分类,可多选
    known_quantities: list[str] = []
    unknown_quantities: list[str] = []
    deliverables: list[str] = []               # 要求产出的具体对象
    domain: str | None = None                  # v3 (Phase 1.2): free-text 领域,如 "heat-transfer"


class DataFile(BaseModel):
    """A user-provided data file."""
    model_config = ConfigDict(frozen=True)

    filename: str
    path: str
    format: Literal["csv", "xlsx", "txt", "json", "mat", "parquet", "other"]
    size_bytes: int
    preview_head: str = ""                     # first few lines for LLM context


class ProblemSpec(BaseModel):
    """Structured representation of a competition problem."""

    title: str
    contest: Literal["cumcm", "meisai", "tongjian"] = "cumcm"
    year: int | None = None
    problem_letter: str | None = None          # "A" / "B" / "C"
    background: str
    sub_problems: list[SubProblem]
    data_files: list[DataFile] = []
    raw_text: str = ""                         # 原赛题全文,供 LLM 引用
    parsed_at: datetime = Field(default_factory=_now)


# ============================================================================
# Modeling — produced by Modeler agent
# ============================================================================


class Assumption(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str                        # "A1" / "A2"
    statement: str
    justification: str
    potential_violation: str = ""  # 假设可能不成立的场景


class Symbol(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str                    # LaTeX, e.g. "x_i"
    meaning: str
    unit: str = ""


class CandidateModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str                      # e.g. "线性规划" / "LSTM" / "AHP"
    pros: list[str]
    cons: list[str]
    applicable_when: str


class ModelSpec(BaseModel):
    """One model for one sub-problem."""

    sub_problem_id: str
    candidates: list[CandidateModel]
    chosen: str                    # name from candidates
    rationale: str

    # The chosen formulation
    objective_latex: str = ""
    constraints_latex: list[str] = []
    formulation_explanation: str = ""


# ============================================================================
# Coding — produced by Coder + Plotter agents
# ============================================================================


class CellStatus(str, Enum):
    PENDING = "pending"
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"


class CodeCell(BaseModel):
    """One Jupyter cell execution record.

    Kernel is stateful — later cells can reference variables from earlier cells.
    """

    cell_id: str                   # ulid-like
    purpose: str                   # "load_data" / "fit_model_q1" / ...
    source: str                    # python code
    status: CellStatus = CellStatus.PENDING
    stdout: str = ""
    stderr: str = ""
    error_name: str = ""
    error_value: str = ""
    traceback: str = ""
    result_vars: list[str] = []    # 新定义的变量
    created_at: datetime = Field(default_factory=_now)
    duration_sec: float = 0.0
    retry_count: int = 0


class Figure(BaseModel):
    """A plot produced by Plotter agent."""
    model_config = ConfigDict(frozen=True)

    figure_id: str                 # "fig_q1_convergence"
    caption: str
    png_path: str                  # relative to workspace
    pdf_path: str = ""             # for LaTeX
    source_cell_id: str            # which CodeCell produced it
    sub_problem_id: str = ""


class ResultTable(BaseModel):
    """A results table produced by Coder agent."""
    model_config = ConfigDict(frozen=True)

    table_id: str                  # "tab_q1_sensitivity"
    caption: str
    markdown: str
    latex: str
    csv_path: str = ""
    source_cell_id: str
    sub_problem_id: str = ""


# ============================================================================
# Writing — produced by Writer agent
# ============================================================================


class SectionName(str, Enum):
    ABSTRACT = "abstract"
    PROBLEM_RESTATE = "problem_restate"
    PROBLEM_ANALYSIS = "problem_analysis"
    ASSUMPTIONS = "assumptions"
    SYMBOLS = "symbols"
    MODEL_BUILD = "model_build"              # 每问一节
    MODEL_SOLVE = "model_solve"              # 每问一节
    VALIDATION = "validation"
    SENSITIVITY = "sensitivity"
    STRENGTHS_WEAKNESSES = "strengths_weaknesses"
    EXTENSIONS = "extensions"
    REFERENCES = "references"
    APPENDIX = "appendix"


class SectionDraft(BaseModel):
    """A single section's markdown draft."""

    section: SectionName
    sub_problem_id: str = ""        # non-empty for MODEL_BUILD / MODEL_SOLVE
    markdown: str
    word_count: int
    figures_referenced: list[str] = []   # figure_ids
    tables_referenced: list[str] = []    # table_ids
    citations_used: list[str] = []
    generated_by: str                    # which Writer variant
    generated_at: datetime = Field(default_factory=_now)


# ============================================================================
# Citations
# ============================================================================


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str                        # "chen2022logistics"
    type: Literal["journal", "book", "thesis", "conference", "web", "manual"]
    authors: list[str]
    year: int
    title: str
    venue: str = ""
    doi: str = ""
    url: str = ""
    provenance_hash: str = ""      # hash of connector response (anti-fabrication)


# ============================================================================
# Review — produced by Reviewer agent (v0.4)
# ============================================================================


class ReviewSeverity(str, Enum):
    CRITICAL = "critical"   # must fix before submitting
    HIGH = "high"           # strong suggestion
    MEDIUM = "medium"
    LOW = "low"             # nice-to-have


class ReviewVerdict(str, Enum):
    APPROVE = "approve"
    REVISE = "revise"
    REJECT = "reject"


class ReviewIssue(BaseModel):
    """One concrete issue pointing at one section / paragraph."""
    model_config = ConfigDict(frozen=True)

    severity: ReviewSeverity
    section: SectionName
    sub_problem_id: str = ""
    quote: str = ""                # snippet of offending text (optional)
    issue: str                     # what's wrong
    suggestion: str = ""           # how to fix


class ReviewCard(BaseModel):
    """One Reviewer run's output."""
    model_config = ConfigDict(frozen=True)

    run_id: str
    created_at: datetime = Field(default_factory=_now)
    verdict: ReviewVerdict
    overall_comment: str           # 2-4 sentence summary
    issues: list[ReviewIssue]
    estimated_readiness: float = 0.0   # [0, 1]
    model_used: str = ""


# ============================================================================
# Budget — token cost tracking
# ============================================================================


class CostRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    timestamp: datetime = Field(default_factory=_now)
    agent: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class Budget(BaseModel):
    """Mutable — tracks cumulative spend for a paper."""

    paper_slug: str
    budget_limit_usd: float = 15.0
    consumed_usd: float = 0.0
    records: list[CostRecord] = []

    def remaining(self) -> float:
        return max(0.0, self.budget_limit_usd - self.consumed_usd)

    def add(self, rec: CostRecord) -> None:
        self.records.append(rec)
        self.consumed_usd += rec.cost_usd

    def extend(self, extra_usd: float) -> None:
        """P8-C: Extend budget limit by extra_usd.

        Used by `mcm resume --extend-budget` and the automatic resume guard in
        run_pipeline. Raises ValueError on non-positive input so callers cannot
        silently pass 0.0 and think they extended the budget.
        """
        if extra_usd <= 0:
            raise ValueError(f"extra_usd must be positive, got {extra_usd}")
        self.budget_limit_usd += extra_usd


# ============================================================================
# Paper-wide state — persisted across sessions
# ============================================================================


class PipelineStage(str, Enum):
    INIT = "init"
    PROBLEM_PARSED = "problem_parsed"
    CRITIQUED = "critiqued"
    MODELED = "modeled"
    CODED = "coded"
    PLOTTED = "plotted"
    WRITTEN = "written"
    RENDERED = "rendered"
    FAILED = "failed"


class PendingSignoff(BaseModel):
    """A gate awaiting human input."""
    model_config = ConfigDict(frozen=True)

    stage: str
    prompt: str
    created_at: datetime = Field(default_factory=_now)
    minutes_path: str = ""


class PaperState(BaseModel):
    """The full persisted state of one paper project."""

    paper_slug: str
    workspace: str                     # absolute path to ~/.mcm/workspace/{slug}/
    contest: Literal["cumcm", "meisai", "tongjian"] = "cumcm"
    current_stage: PipelineStage = PipelineStage.INIT
    completed_stages: list[PipelineStage] = []
    pending_signoff: PendingSignoff | None = None

    # Artifacts built up through the pipeline
    problem: ProblemSpec | None = None
    models: list[ModelSpec] = []
    assumptions: list[Assumption] = []        # aggregated across sub-problems
    symbols: list[Symbol] = []                # deduped across sub-problems
    code_cells: list[CodeCell] = []
    figures: list[Figure] = []
    tables: list[ResultTable] = []
    sections: list[SectionDraft] = []
    citations: list[Citation] = []
    review_cards: list[ReviewCard] = []        # v0.4: Reviewer agent history
    critique_result: dict[str, Any] | None = None  # P2-4: DeepSeek pre-grill result

    # Coder execution summary per sub-problem — needed for Writer + resume.
    # Keyed by sub_problem_id → list of {task_purpose, success, stdout_tail, fig_ids}
    coder_outcomes: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)

    # P0-1 (v0.6.5): user-supplied data spec (paths, schemas, domain rules).
    # Injected verbatim into every framework step prompt as a "## 领域规则" tail.
    # None when user didn't pass --data-spec — callers must check before reading.
    data_spec: dict[str, Any] | None = None

    # P0-2 (v0.6.5): per-sub-problem evidence that the Coder really loaded data.
    # Each entry is a list of (resolved_absolute_path, row_count) tuples captured
    # by the kernel-side `_mcm_load_log` monkey-patch on pandas/polars readers.
    # stage_code uses this to detect "LLM hallucinated N=5000 sample-size" failures
    # — empty list / total rows < threshold ⇒ FAIL the stage instead of letting
    # downstream Writer fabricate a paper from non-data.
    data_loaded_evidence: dict[str, list[tuple[str, int]]] = Field(default_factory=dict)

    # P1-6 (v0.6.6): warnings raised when sub-problem statements call for raw
    # data types (分时/分钟/tick) but only derived files cover them. Surfaced in
    # data_source section so the paper doesn't claim "we used minute data" when
    # it actually used a pre-aggregated table.
    raw_data_warnings: list[str] = Field(default_factory=list)

    # P3-A: 受控重跑的固定 plan seed。
    # 当此字段非空时，stage_code 跳过 LLM plan_tasks，直接使用缓存的 task 列表。
    # 格式：{sub_id: [{purpose, hint, task_type, produces, critical}, ...]}
    # 用 `mcm plan-seed --slug X` 从现有 run 提取，然后 `mcm start --slug Y --plan-seed X`
    # 使用，确保 v_n vs v_{n+1} 的唯一变量是框架修复，而不是 LLM plan 随机性。
    seeded_coder_plan: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)

    budget: Budget = Field(default_factory=lambda: Budget(paper_slug=""))
    last_updated: datetime = Field(default_factory=_now)

    def save(self, path: Path | None = None) -> Path:
        """Serialize to paper_state.json."""
        target = path or Path(self.workspace) / "paper_state.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            self.model_dump_json(indent=2, exclude_none=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: Path) -> PaperState:
        """Load from paper_state.json."""
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


# ============================================================================
# LLM invocation — for framework engine
# ============================================================================


class LLMRequest(BaseModel):
    """A prepared LLM call."""
    model_config = ConfigDict(frozen=True)

    messages: list[dict[str, Any]]
    model: str
    temperature: float = 0.3
    max_tokens: int = 4000
    response_format: Literal["text", "json_object"] = "text"


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    duration_sec: float
    raw: dict[str, Any] = Field(default_factory=dict)
