from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal, List

from ..constants import MAX_CLIENT_ID_LEN, MAX_INT4

# Length caps below protect against unbounded payloads. Values are
# generous ceilings, not validation — they should never reject legitimate
# input from any client wrapper in this repo.
MAX_NUMBER_LEN = 10_000          # composites/factors: ECM range tops out far below this
MAX_RAW_OUTPUT_LEN = 1_048_576   # 1 MB; GMP-ECM/YAFU output is typically <100 KB
MAX_ID_LEN = 256                 # project, sigma, work_id
MAX_PROGRAM_LEN = 50             # program and program_version are VARCHAR(50)
MAX_LEGACY_FACTOR_LEN = 2_000    # factor_found: must fit a btree entry (2,704 bytes)
MAX_CHECKSUM_LEN = 128           # SHA-256 hex is 64; cap allows prefixes
# Stage bounds. B2 must fit the BIGINT column. The B1 cap is about four orders
# of magnitude above anything submitted so far (ECM max 7.5e10, P-1 2.5e10) and
# below where the t-level calculation breaks (default B2 at B1 = 1e17). An
# unbounded B1 or B2 could otherwise store a class that fails every later
# recalculation of that composite.
MAX_B1 = 10**15
MAX_B2 = 2**63 - 1


class ParametersSchema(BaseModel):
    b1: int = Field(..., ge=0, le=MAX_B1, description="Stage 1 bound (0 for methods without one, e.g. NFS)")
    b2: Optional[int] = Field(default=None, ge=0, le=MAX_B2, description="Stage 2 bound (optional; None or -1 = GMP-ECM default, 0 = stage 1 only)")
    curves: Optional[int] = Field(default=None, ge=0, le=MAX_INT4, description="Number of curves requested")
    parametrization: Optional[int] = Field(default=None, ge=0, le=4, description="ECM parametrization type (0-4; 4 = twisted Edwards Z/6, GMP-ECM gpu-stage1-dynamic)")
    sigma: Optional[str] = Field(default=None, max_length=MAX_ID_LEN, description="ECM curve parameter (can include parametrization like '3:12345' or just '12345')")
    a: Optional[int] = Field(default=None, description="PP1 base parameter")

    @field_validator("b2", mode="before")
    @classmethod
    def normalize_default_b2(cls, v: object) -> object:
        # The client uses -1 for "GMP-ECM's default B2" (client/lib/arg_parser.py),
        # and standard mode can forward it unchanged. The server stores the
        # default as None. Rejecting -1 would lose the result; storing it would
        # break every later t-level calculation for the composite.
        if v == -1:
            return None
        return v

class FactorWithSigma(BaseModel):
    factor: str = Field(..., max_length=MAX_NUMBER_LEN, description="The factor value")
    sigma: Optional[str] = Field(default=None, max_length=MAX_ID_LEN, description="Sigma value that found this factor (ECM only)")

class ResultsSchema(BaseModel):
    # Stored as sent when factors_found is also given (only the list is checked
    # against the composite then), so its form is restricted here.
    factor_found: Optional[str] = Field(default=None, max_length=MAX_LEGACY_FACTOR_LEN, pattern=r"^[0-9]+$", description="Factor found (if any) - DEPRECATED: use factors_found for multiple factors")
    factors_found: Optional[List[FactorWithSigma]] = Field(default=None, description="List of factors found with their sigmas (preferred over factor_found)")
    curves_completed: int = Field(..., ge=0, le=MAX_INT4, description="Actual curves completed")
    execution_time: Optional[float] = Field(default=None, description="Execution time in seconds")

    @field_validator("factor_found", mode="before")
    @classmethod
    def empty_factor_is_none(cls, v: object) -> object:
        # Some clients send "" for "no factor". Stored as "", it counted as a
        # factor and let a residue complete without its curves.
        return None if v == "" else v

class SubmitResultRequest(BaseModel):
    composite: str = Field(..., max_length=MAX_NUMBER_LEN, description="The number being factored")
    project: Optional[str] = Field(default=None, max_length=MAX_ID_LEN, description="Project name (optional)")
    client_id: str = Field(..., max_length=MAX_CLIENT_ID_LEN, description="Client identifier")
    method: Literal["ecm", "pm1", "pp1", "qs", "nfs"] = Field(..., description="Factorization method")
    program: str = Field(..., max_length=MAX_PROGRAM_LEN, description="Program used (e.g., 'gmp-ecm', 'yafu')")
    program_version: Optional[str] = Field(default=None, description="Program version (truncated server-side at MAX_PROGRAM_LEN)")
    parameters: ParametersSchema
    results: ResultsSchema
    raw_output: Optional[str] = Field(default=None, description="Full program output (truncated server-side at MAX_RAW_OUTPUT_LEN)")
    residue_checksum: Optional[str] = Field(default=None, max_length=MAX_CHECKSUM_LEN, description="SHA-256 checksum of residue file (for stage 2 work from residue pool)")
    work_id: Optional[str] = Field(default=None, max_length=MAX_ID_LEN, description="Work assignment ID this result fulfills (pins the composite without string matching)")

    @field_validator("program_version")
    @classmethod
    def truncate_program_version(cls, v: Optional[str]) -> Optional[str]:
        # Descriptive only, so a long build string must not lose the result
        return v[:MAX_PROGRAM_LEN] if v is not None else None

    @field_validator("raw_output")
    @classmethod
    def truncate_raw_output(cls, v: Optional[str]) -> Optional[str]:
        # Truncate rather than reject — losing log tail is fine, losing the
        # factorization result because logs are big is not.
        if v is not None and len(v) > MAX_RAW_OUTPUT_LEN:
            return v[:MAX_RAW_OUTPUT_LEN] + "\n...[truncated by server]"
        return v

class ErrorDetail(BaseModel):
    type: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    field: Optional[str] = Field(default=None, description="Field that caused error (if applicable)")

class SubmitResultResponse(BaseModel):
    status: Literal["success", "error"] = Field(..., description="Request status")
    attempt_id: Optional[int] = Field(default=None, description="Created attempt ID")
    composite_id: Optional[int] = Field(default=None, description="Composite ID")
    message: str = Field(..., description="Status message")
    factor_status: Optional[Literal["new_factor", "known_factor", "no_factor", "duplicate"]] = Field(
        default=None, description="Factor discovery status"
    )
    residue_completed: bool = Field(
        default=False,
        description="True if the linked residue was completed server-side in this call "
                    "(client may skip the separate /residues/{id}/complete call)"
    )
    new_t_level: Optional[float] = Field(
        default=None,
        description="Composite's current t-level after this submission (set when a residue was completed)"
    )
    errors: Optional[List[ErrorDetail]] = Field(default=None, description="Detailed error information")