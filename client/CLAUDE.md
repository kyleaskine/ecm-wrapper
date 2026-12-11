# Client CLAUDE.md

Implementation details for the ECM client components. See also the [root CLAUDE.md](../CLAUDE.md) for project overview and dev commands.

## Entry Points (Two Separate Scripts by Design)

| Script | Purpose | Composite Source | Residue Handling |
|--------|---------|------------------|------------------|
| `ecm_client.py` | Server-coordinated work | From server API | Upload/download via server |
| `ecm_wrapper.py` | Local/manual factorization | `--composite` argument | Local files only |

**`ecm_client.py`** - Server-coordinated modes:
- Auto-work: Continuously requests work from server
- `--composite`: Target specific composite (server provides t-level info)
- `--pm1`: P-1 sweep (1 curve per composite, B1 from target t-level)
- `--pp1`: P+1 sweep (3 curves per composite, configurable with `--pp1-curves`)
- `--p1`: Combined P-1 + P+1 sweep per composite
- `--stage1-only`: Upload residues to server
- `--stage2-only`: Download residues from server (with `--min-b1`/`--max-b1` filters)

**`ecm_wrapper.py`** - Local/manual modes:
- Requires `--composite` argument
- `--stage2-only <file>`: Process a local residue file
- `--stage1-only` with `--upload`: Save locally and optionally upload

### Parser Architecture
Both entry points use parsers defined in `lib/arg_parser.py`:
- `create_client_parser()` - For `ecm_client.py` (server-coordinated)
- `create_ecm_parser()` - For `ecm_wrapper.py` (local/manual)
- `create_yafu_parser()` - For `yafu_wrapper.py`

Note: `--stage2-only` has different semantics in each parser:
- In `create_client_parser()`: Boolean flag (downloads from server)
- In `create_ecm_parser()`: String path to local residue file

### Submission Flag Behavior
- **`ecm_wrapper.py`**: Default = no submission. Use `--submit` to opt-in.
- **`ecm_client.py`**: Default = always submits. Use `--no-submit` to opt-out.

## V2 API (Config-Based Architecture)

The ECM wrapper uses a modern config-based API (v2) with typed configuration objects and strongly-typed return values.

### Configuration Classes (`lib/ecm_config.py`)

**ECMConfig** - Standard ECM execution:
```python
config = ECMConfig(
    composite="123456789012345",
    b1=50000,
    b2=5000000,         # Optional, None = GMP-ECM default
    curves=100,
    sigma=None,          # Optional: int or "3:N" string format
    parametrization=1,   # 1=CPU (Montgomery), 3=GPU (Twisted Edwards)
    threads=1,
    verbose=False,
    use_gpu=False,       # Auto-sets parametrization=3 if True
    method="ecm"         # 'ecm', 'pm1', 'pp1'
)
result = wrapper.run_ecm_v2(config)
```

**TwoStageConfig** - GPU stage 1 + CPU stage 2:
```python
config = TwoStageConfig(
    composite="123456789012345",
    b1=110000000,
    b2=11000000000000,
    stage1_curves=3000,
    stage2_curves_per_residue=1000,
    stage1_parametrization=3,  # GPU
    stage2_parametrization=1,  # CPU
    threads=8,
    save_residues="residues/output.txt",  # Optional path
    no_submit=False
)
result = wrapper.run_two_stage_v2(config)
```

**MultiprocessConfig** - Parallel CPU workers:
```python
config = MultiprocessConfig(
    composite="123456789012345",
    b1=50000,
    total_curves=1000,
    curves_per_process=100,
    num_processes=8,       # Auto-detects CPU count if None
    parametrization=1,
    verbose=False
)
result = wrapper.run_multiprocess_v2(config)
```

**TLevelConfig** - Progressive t-level targeting:
```python
config = TLevelConfig(
    composite="123456789012345",
    target_t_level=35.0,
    b1_strategy="optimal",  # 'optimal', 'conservative', 'aggressive'
    parametrization=1,       # Auto-switches to 3 if use_two_stage=True
    threads=1,
    use_two_stage=False,
    project="my-project",
    no_submit=False,
    work_id=None             # For auto-work batch submissions
)
result = wrapper.run_tlevel_v2(config)
```

### FactorResult Return Type (`lib/ecm_config.py:166`)

All v2 methods return a `FactorResult` object:
```python
result = wrapper.run_ecm_v2(config)
result.success       # bool
result.factors       # List[str]
result.sigmas        # List[Optional[str]]
result.curves_run    # int
result.execution_time  # float
result.raw_output    # Optional[str]

for factor, sigma in result.factor_sigma_pairs:
    print(f"Factor {factor} found with sigma {sigma}")
```

### Config Validation (ECMConfigValidation Mixin)

All config classes inherit from `ECMConfigValidation` mixin:
- `_validate_composite(composite)` - Ensures composite is non-empty
- `_validate_b1(b1)` - Ensures B1 is positive
- `_validate_method(method)` - Validates method is 'ecm', 'pm1', or 'pp1'
- `_validate_parametrization(param)` - Validates param is 0-4

## WorkMode Pattern (lib/work_modes.py)

Auto-work mode (`ecm_client.py`) uses a Strategy pattern:
- **StandardAutoWorkMode** - Regular ECM work from server assignments
- **P1WorkMode** - P-1/P+1 sweep across composites (`--pm1`, `--pp1`, `--p1`)
- **Stage1ProducerMode** - GPU stage 1 only, uploads residues to server
- **Stage2ConsumerMode** - Downloads residues from server, runs stage 2

Each mode implements the `WorkMode` abstract base class with template method `run()`:
```python
class WorkMode(ABC):
    def run(self) -> int:
        while self.should_continue():
            work = self.request_work()
            result = self.execute_work(work)
            self.submit_results(work, result)
            self.complete_work(work)
        return self.completed_count
```

## Auto-Work Mode

**API Methods** (`lib/api_client.py`):
- `get_ecm_work()` - Request work from `/ecm-work` endpoint
- `get_p1_work()` - Request P-1/P+1 work from `/p1-work` endpoint
- `complete_work()` - Mark work complete via `POST /work/{work_id}/complete`
- `abandon_work()` - Release work via `DELETE /work/{work_id}`
- `upload_residue()` - Upload residue file to server (decoupled two-stage)
- `get_residue_work()` - Request stage 2 work from residue pool
- `download_residue()` - Download residue file for stage 2 processing
- `complete_residue()` - Mark stage 2 complete, supersede stage 1
- `abandon_residue()` - Release residue claim

Stage-1 requests send `stage1_only=true` and, when provided, `requested_b1`
from `--b1`. `get_ecm_work()` omits `timeout_days` by default so the server can
choose the same one/two/five-day B1 tiers as stage-2 claims. Without an override,
the server matches `Stage1ProducerMode`'s current-t-level B1 selection; keep these
selectors in sync. Explicit API timeouts still override the defaults. Both
client and server need the update; existing assignments are not extended.

## P-1/P+1 Sweep Mode (2026-02)

**New design** (`P1WorkMode` in `lib/work_modes.py`):
- Three mutually exclusive flags: `--pm1`, `--pp1`, `--p1`
- Uses dedicated `/p1-work` endpoint that filters composites by PM1/PP1 coverage
- Server calculates B1 one step above composite's target t-level, returns in response
  - Example: target_t=48 → next entry ≥ 48 is t50 (B1=43M) → one above = t55 → B1=110M
  - Client caps by config `pm1_b1` / `pp1_b1` values
- B2 omitted (GMP-ECM uses its default ratio)
- Per composite: PM1 runs 1 curve, PP1 runs N curves (default 3, `--pp1-curves`)
- If PM1 finds a factor, PP1 is skipped

**Client API**: `get_p1_work()` in `lib/api_client.py`, `request_p1_work()` in `lib/work_helpers.py`
**B1 lookup**: `get_b1_above_tlevel()` in `lib/ecm_math.py`
**Config values**: `typed_config.py` handles scientific notation strings via `_safe_int()`

## Decoupled Two-Stage ECM

**Workflow:**
```
Stage 1 (GPU): Request work → Run stage 1 (B2=0) → Submit → Upload residue
Stage 2 (CPU): Request residue → Download → Run stage 2 → Submit → Complete (supersedes stage 1)
```

**Usage:**
```bash
python3 ecm_client.py --stage1-only --b1 110000000 --curves 3000  # GPU implied
python3 ecm_client.py --stage2-only --b2 11000000000000 --workers 8
python3 ecm_client.py --stage2-only --gpu   # GPU stage 2 (see GPU Stage 2 below)
```

## GPU Stage 2 (GMP-ECM GPU stage 2 builds, 2026-11)

GMP-ECM builds from the `gpu-stage1-dynamic` branch (`../gmp-ecm`) run stage 2
on the GPU: plain `-gpu` now does **both** stages on the GPU (`-cpustage2`
restores GPU stage 1 + CPU stage 2), and `-gpu -resume FILE` batches saved
residues onto the GPU. The version string is unchanged (7.0.6), so
`gpu_stage2_supported()` (`lib/ecm_command.py`) probes `ecm -h` for
`-cpustage2`, cached per binary path once the binary answers (a probe that
could not run is retried).

- **When the GPU is used** (`resolve_use_gpu()` in `lib/arg_parser.py`):
  `--no-gpu`, else `--gpu`, else implied for ECM stage 1 in `--stage1-only` and
  `--two-stage` (no `--gpu` needed there). Everything else needs an explicit
  `--gpu`. **`gpu_enabled` in config never turns the GPU on**: it only records
  that the machine has one (interactive menu, setup.py), so a CPU worker never
  takes the card from a `--stage1-only` producer on the same machine.
- **Stage 2 on the GPU**: `--stage2-only --gpu` (both `ecm_client.py` and
  `ecm_wrapper.py`) runs `GPUStage2Executor` (`lib/stage2_executor.py`): one
  `ecm -gpu -resume FILE B1-B1 B2` process per residue file, never split.
  `create_stage2_executor()` picks GPU vs the CPU `Stage2Executor` and falls
  back to CPU workers (warning) on builds without GPU stage 2. If the GPU run
  fails (exit 1, e.g. out of GPU memory) the file is rerun on the CPU workers;
  with no fallback workers `executor.failed` is set and the consumer reports
  failure. Non `-param 3` residues (`PARAM=` in the file) go straight to the
  CPU pool (GMP-ECM would run them one at a time on one core). Both executors
  expose the same result fields (`failed`, `error_message`, `factor_sigmas`
  with each factor's own sigma, `b2_used`), so callers don't branch on the
  type. A run that completed no curves and found nothing (e.g. stopped before
  it started) is not a success, so no empty stage 2 attempt is submitted.
  Output is saved to `<tmp>/ecm_stage2_logs/gpu_<time>.log` (CPU workers:
  `worker_<n>_<time>.log`). The pipelined two-stage path stays CPU-only for
  stage 2. B2 for the GPU consumer: B2 dictionary, then `--b2`, then
  `--b2-multiplier`, else GMP-ECM's default (`-1`), not the server's
  CPU-oriented `suggested_b2` (CPU consumers keep that). With `-1`, the
  consumer passes `cpu_b2=suggested_b2` to `create_stage2_executor()`, so any
  run that lands on CPU workers (binary without GPU stage 2, GPU failure
  fallback) uses the suggestion, not GMP-ECM's far larger CPU default. If the
  GPU's default B2 isn't found in the output, the attempt is a failure (no
  B2 would let the server credit its own default), unless a factor was
  found, which is then submitted at the suggestion. CPU `Stage2Executor`
  reports an explicit B2 as `b2_used`.
- **Both stages on the GPU**: explicit `--gpu` *without*
  `--two-stage`/`--multiprocess`/`--stage1-only`/`--stage2-only`
  (`resolve_gpu_both()`) — `TLevelConfig.use_gpu` runs each t-level step as
  one `ecm -gpu -c 1` process **per GPU batch** (GMP-ECM rounds `-c` up to one
  full batch, so no extra curves) with GMP-ECM's default B2, submitting each
  batch as it finishes (2026-12: a single process per step lost ~31 GPU-hours
  of finished batches to a reboot, and outlived its 24 h claim; each
  submission now also renews the claim server-side). A first Ctrl+C stops
  after the current batch. Any t-level run interrupted after completing
  curves submits them (it used to drop them); auto-work B1/B2 mode passes
  `use_gpu` to `ECMConfig`. Strictly sequential, never pipelined. Interactive
  menu option [3] "GPU Full". A failed GPU step (exit 1, or no curves
  completed) stops the t-level run without crediting or submitting it.
  `--one-batch` (auto-work, with `--gpu`) instead runs a single GPU batch per
  assignment through the B1/B2 path, then completes the assignment: for
  short sessions like Colab. B1/curves come from `one_gpu_batch_params()`
  (`lib/work_helpers.py`), shared with `--stage1-only`: the B1 for the next
  t-level above the composite's current one, or `--b1`, either way floored at
  `MIN_BATCH_B1` = 250k; curves `--curves` (must be > 0) or
  `gpu.curves_per_batch`, i.e. one full batch unless a `--gpu-curves` cap is
  smaller than that. The B2 dictionary is looked up with this client-chosen
  B1 (base `run()` only matches the server's). A batch whose stage 1 found
  a factor completes 0 curves (GMP-ECM skips stage 2 for the batch) and is
  still submitted: `_submit_ecm_results` rejects 0 curves only without
  factors. The work request
  sets `stage1_only` so the server sizes the claim the same way. Factors
  are split into primes (`split_into_distinct_primes()` in `lib/ecm_math.py`,
  shared with the multiprocess path), each keeping its sigma.
- **Batch sizes**: GMP-ECM now sizes GPU batches per input (fill the GPU for the
  chosen kernel): ~35k curves at 200 bits, ~17.6k at 500 bits, ~2.9k at 3000
  bits on a 46-SM card. `-c N` rounds up to whole batches. `--gpu-curves` caps
  batches (and, with `--stage2-only --gpu`, residues per GPU stage 2 batch).
- **Curve counting** (`count_completed_curves()` in `lib/parsing_utils.py`):
  only completion lines count, never the requested count or the `(N curves)`
  on a batch's `Using` line (printed before any work). A GPU batch counts N on
  `Computing N Step 2 [on CPU ]took`; without one, its `Curve i Step 2 took`
  lines (CPU stage 2 stopped part way), else 0 - including a batch whose stage
  1 found a factor, since GMP-ECM then skips stage 2 for the whole batch (a
  t-level step like that is still submitted, for its factor). Plain CPU curves
  count per `Step 2 took`. Stage 1 only runs use `count_gpu_stage1_curves()`.
  These counters only apply to ECM: `-gpu` is never passed for P-1/P+1.
- **B2 accounting** (`b2_used` on `FactorResult`/`BatchResult`): the GPU's B2
  can differ from the one asked for — an explicit B2 is rounded *up* (1.5e9 ->
  2.14e9 at B1=3M), and where the polynomial GPU stage 2 cannot run (`GPU:
  baby-step giant-step`) the default is 100*B1. GMP-ECM's `Using B1=...,
  B2=...` line shows the B2 that ran; `_execute_ecm_primitive` and
  `GPUStage2Executor` parse it once (`parse_b2_used()`, smallest across
  batches) and `run_two_stage` records its stage 2 B2 (100*B1 when none was
  given). Every submit path (t-level steps, auto-work B1/B2, the stage 2
  consumer, `ecm_wrapper.py`'s `submit_ecm_result`) sends `b2_used` when set.
  `ecm_wrapper.py` also reports the `-param` each mode actually ran
  (`_parametrization_run()`: residue's own for `--stage2-only`, 3 for GPU
  stage 1 even without `--gpu`).
- **Ctrl+C**: level 2 stops after the current GPU *batch* (a batch is
  all-or-nothing); with no `--gpu-curves` cap a residue file is one batch. A
  level 2 press before GPU stage 2 starts (e.g. during the residue download)
  skips the run. In GPU t-level mode (`--standard --gpu`) level 2 SIGINTs the
  running `ecm` (exit -2), as for `--stage1-only`: the step is treated as
  interrupted, credited only with completed batches, and the t-level loop
  stops there instead of starting the remaining steps.
- **Measured** (RTX 5070 Ti, C140, B1=3M, B2=1.5e9): 17,664 residues in 69 s
  on the GPU vs ~8 min estimated on 24 CPU workers.

## GPU -param 4 (twisted Edwards Z/6, 2026-12)

GMP-ECM's `gpu-stage1-dynamic` branch (gchilders/gmp-ecm c1dea92) adds
`-param 4`: twisted Edwards curves with torsion Z/6 and smoother group orders,
needing about 0.81x the curves of param 3 per t-level. It is that build's
`-gpu` default up to 24,572 bits, and param 3 above that.
- **Running it** (`gpu_param_args()`, `lib/ecm_command.py`, applied in
  `_execute_ecm_primitive`, which every GPU ECM run passes through, except
  `-resume`): the configs still default GPU work to 3. On a build with param
  4 (`gpu_param4_supported()` probes `ecm -h` for "torsion Z/6", cached like
  the `-cpustage2` probe) that default is passed as **no `-param` at all**,
  so GMP-ECM chooses. An explicit `-param 4` turns its fallbacks to 3 into
  errors: builds compiled without the kernels (they still document param 4),
  `GMPECM_EDW_KERNEL`, and inputs too large for the kernel set. Older builds
  get `-param 3` as before. `programs.gmp_ecm.gpu.param` (3 or 4) pins it.
  An explicit `--param 4` is passed through; `--param 3` is
  indistinguishable from the default, so pin `gpu.param: 3` instead. A
  sigma with a `P:` prefix carries its own param, so `-param` is omitted
  (`-param 4 -sigma 3:S` is a GMP-ECM error). A bare sigma keeps the param
  asked for.
- **Planning** (`resolve_gpu_param()`): predicts 4 on such builds for
  inputs up to 24,572 bits (an expression such as `2^1277-1` is assumed to
  fit), else 3, or the pin. `run_tlevel_v2` (GPU) and the pipelined
  `TLevelBatchProducer.param` plan with it, and switch to the param GMP-ECM
  reports if that differs.
- **Reporting what ran**: `parse_param_used()` (`lib/parsing_utils.py`) reads
  `sigma=P:` from GMP-ECM's `Using B1=...` line into the primitive's
  `parametrization`, carried by `FactorResult`/`BatchResult`. T-level history
  and every GPU submit path (t-level steps, pipelined batches, B1/B2 mode,
  `--stage1-only` producer, `ecm_wrapper.py`) use it, never a hardcoded 3.
  Stage 2 consumers already send the residue's own `PARAM` (server-parsed).
- **Local t-level math**: the client's t-level binary (0.9.6) crashes on
  `p=4`, so `ecm_math` passes param 4 to it as param 0 (`_binary_param()`,
  also rewriting `p=4` in history strings). That's about 3.5% more curves
  than param 4 needs, so it over-plans and never over-credits; the server
  credits param 4 exactly (see `server/CLAUDE.md`).
- **Sigmas**: the factor/sigma regexes accept any `P:` prefix
  (`GPU_FACTOR` captures the whole `P:S`, which used to be hardcoded
  `-sigma 3:`). Residue-correlated sigmas take the residue's own `PARAM`.
- **Residue claims**: consumers send `supports_param4`
  (`gpu_param4_supported()`) to `/residues/work`, and the server withholds
  `PARAM=4` residues from clients that don't. An older build cannot rebuild
  those curves, and would otherwise fail each one in turn.
- **GPU stage 2**: `gpu_stage2_params()` is {3, 4} on param-4 builds, else {3}.
  `GPUStage2Executor` and `Stage2ConsumerMode` send a file to the GPU only
  if all its residues share one of those params; anything else goes to CPU
  workers.
- **Tests**: `tests/conftest.py` simulates a build without param 4 by default
  (the fakes carry Mock binary paths); `tests/test_gpu_stage2.py` (`TestParam4Probe`,
  `TestResolveGpuParam`, `TestPrimitiveGpuParam`, `TestTLevelGpuParam4`,
  `TestTLevelBinaryParam4`, `TestStage2Param4`, `TestGPUStage2ExecutorParam4`).

## T-Level Calculation Details

T-level mode uses a hybrid approach:

1. **Cached transitions** (`lib/ecm_math.py:168`): Standard 5-digit increments (t20→t25, t25→t30, etc.)
   - Separate caches for parametrization 1 (CPU) and 3 (GPU)
2. **Direct t-level binary calls**: Non-standard targets (e.g., t35→t38.75)
   - Uses `calculate_curves_to_target_direct()` with `-w`, `-t`, `-b`, `-p` flags
3. **Parametrization awareness**: p=1 (CPU) and p=3 (GPU) give different t-levels for same curves

## Output Parsing

- **ECM**: `parse_ecm_output_multiple()` (lib/parsing_utils.py:61)
  - Pattern: `r'Factor found in step \d+: (\d+)'`
  - Composite factor filtering and multi-pattern matching with deduplication
- **YAFU**: `parse_yafu_ecm_output()` and `parse_yafu_auto_factors()` (lib/parsing_utils.py:141-200)
  - Multiple patterns for P/Q notation and factor formats
- **Shared**: Unified subprocess execution via `BaseWrapper.run_subprocess_with_parsing()` (lib/base_wrapper.py:278)

## ResultsBuilder (`lib/results_builder.py`)

Unified builder for constructing ECM results dictionaries:
```python
from lib.results_builder import ResultsBuilder, results_for_ecm, results_for_stage1

results = (ResultsBuilder('123456789', 'ecm')
           .with_b1(50000).with_b2(5000000)
           .with_curves(100, 75)
           .with_parametrization(3)
           .with_execution_time(123.45)
           .build())

# Stage1-only
results = results_for_stage1('123', b1=50000, curves=100, param=1).build()
```

**Key methods:** `with_b1()`, `with_b2()`, `with_curves()`, `with_factors()`, `with_single_factor()`, `add_raw_output()`, `with_parametrization()`, `with_execution_time()`, `as_stage1_only()`, `as_two_stage()`, `as_multiprocess()`, `build()`, `build_no_truncate()`

**Factory functions:** `results_for_ecm()`, `results_for_stage1()`

**Migration note**: `BaseWrapper.create_base_results()` is deprecated - use ResultsBuilder for new code.

## Aliquot Tracker Integration (2026-07)

`aliquot_wrapper.py --tracker` (mutually exclusive with `--factordb`) routes factor
submissions through the aliquot tracker (`../aliquot-tracker`) instead of hitting
FactorDB directly. The tracker submits to FactorDB first (rejecting if FactorDB is
down), records attribution, auto-advances the sequence when fully factored, and
re-registers the next composite with the ECM server.

**Client pieces:**
- `lib/tracker_client.py` — `AliquotTrackerClient`: `get_sequence(start)` via
  `GET /api/sequences/{start}` (accepts the start number directly),
  `submit_factor(sequence_id, factor)` via `POST /api/submit-factor`.
  Auth: `X-Api-Key` header when `aliquot_tracker.api_key` is set (verified
  attribution), otherwise anonymous with `submitterHandle` (defaults to
  `client.username`). Retries transient failures (network/5xx/429 honoring
  Retry-After); 4xx rejections are permanent — the tracker's per-IP rate limiter
  counts failed attempts, so they are never retried.
- `AliquotWrapper.submit_via_tracker()` — the tracker only accepts factors of
  ITS current composite, so factors are submitted **one at a time**, re-reading
  tracker state from each response (multiplicities can differ between the full
  term and the remaining cofactor). The final prime cofactor is never sent:
  FactorDB derives it, the term flips to FF, and the tracker auto-advances.
- `AliquotWrapper._sync_tracker_factors()` — before each progressive-ECM pass,
  factors found so far (trial division, earlier ECM) are pushed to the tracker
  so FactorDB and the ECM server's composite registration stay in lockstep with
  the working cofactor. Best-effort; failures never interrupt factorization.
- `AliquotWrapper.factor_term()` — per-term known-factor reconciliation
  (2026-07): before factoring each term (≥40 digits, submission mode only),
  externally-known prime factors are divided out first. Tracker mode reads
  `knownFactors` from `get_sequence()` (FactorDB-shaped `[[factor, exp], ...]`;
  the tracker's cofactor is verified to divide the term), falling back to a
  direct FactorDB `api?query` lookup; `--factordb` mode queries FactorDB
  directly; offline runs make no network calls. This exists because FactorDB
  trial-divides deeper than the local 10^7 bound, so the ECM server's
  registered composite (the tracker's cofactor) can be smaller than what local
  TD leaves — factoring the stale larger cofactor made every t-level
  submission for the term unattributable (404 after a slow server-side scan).
  Division runs while-divisible, so a wrong external report can't corrupt the
  factorization. The `--resume-factordb` CF/FF resume logic now goes through
  the same method.
- **Fallback**: any tracker failure falls back to the direct FactorDB path
  (`submit_to_factordb`), which self-dedupes against FactorDB; the tracker's
  nightly sync catches up from there.

**ECM t-level upload**: tracker mode flips `no_submit=False` (with
`project='Aliquot'`) in the progressive GMP-ECM `TLevelConfig`, so per-B1-batch
results go to the ECM server (`api.endpoint`). The server matches the submitted
decimal cofactor against `current_composite` of the registered
`aliquot:{start}:i{index}` row. Without `--tracker`, behavior is unchanged
(no ECM submission). YAFU-pretest ECM (`--ecm-program yafu`) does not upload
progress.

**Config** (`client.yaml` / `client.local.yaml`):
```yaml
aliquot_tracker:
  url: https://aliquot.example.com  # required for --tracker
  api_key: <key>    # optional; from {tracker}/profile
  submitter: <name> # anonymous handle fallback
factordb:
  cookie: <fdbuser> # FactorDB auth cookie (was hardcoded in aliquot_wrapper.py)
```

**Tests**: `tests/test_tracker_submission.py` (submission loop, multiplicity
reduction, fallback signaling, config parsing);
`tests/test_factor_term.py` (per-term reconciliation, knownFactors parsing,
permanent-rejection queue behavior).

## Graceful Shutdown

Multi-level Ctrl+C handling for Stage 2 and CPU Stage 1 execution:
- **1st Ctrl+C**: Workers finish current chunks, then submit
- **2nd Ctrl+C**: Workers stop after current curve, then submit
- **3rd Ctrl+C**: Immediate abort

Implementation: `lib/ecm_executor.py` uses `shutdown_level` counter and shared `stop_event`

## Error Handling and Timeouts
- **Subprocess timeouts**: 1 hour for ECM, 2-4 hours for YAFU
- **API submission retries**: Exponential backoff with configurable attempts
- **Raw output preservation**: All outputs saved to `data/outputs/`
- **Failed submission persistence**: JSON files in `data/results/` for manual retry

## File Organization
All data directories are auto-created on first use:
- **Raw outputs**: `data/outputs/` (configured via `execution.output_dir`)
- **Logs**: `data/logs/ecm_client.log` (configured via `logging.file`)
- **Factors found**: `data/factors_found.txt` (human-readable), `data/factors.json` (machine-readable)
- **Residue files**: `data/residues/` (configured via `execution.residue_dir`)
- **Failed submissions**: `data/results/` (for retry via `resend_failed.py`)

## Scientific Notation Support
B1/B2 parameters accept scientific notation: `--b1 26e7`, `--b2 4e11`
Supports: lowercase/uppercase e, decimals (2.6e8), explicit + sign (26e+7)

## Recent Client Bug Fixes

### `--b2 -1` Sent as None (2026-11)
`-1` is the client's "GMP-ECM default B2" sentinel. Only the work loop's submit
(`work_modes/base.py`) converted it, and other paths copy `args.b2` into results
unchanged. `APIClient.build_submission_payload()` now sends `-1` as `None`, as
does `resend_failed.py`'s rebuild of old saved results. Queued payloads built
before the change still carry `-1` and rely on the server's normalization. The
server also normalizes `-1` to `None` (`schemas/submit.py`) and rejects other
negative B2. Before that, one such attempt failed every
recalculation, and the composite's t-level was stored as 0. Test:
`tests/test_api_client.py::test_default_b2_sentinel_sent_as_none`.

### Work Assignment Held When Only Submission Fails (2026-07)
- **Problem**: the work loop had one failure path. `submit_results()` returning
  `False` because the network was down (result safely queued) was treated
  identically to a failed computation: `base.py` called `cleanup_on_failure()`,
  which abandoned the assignment with `reason="execution_error"`. A 38-minute
  P+1 run at B1=850M released its composite back into the pool, where
  `/p1-work`'s `NOT EXISTS` filter (against `ecm_attempts`, which has no row
  until the queued result lands) would hand it to another client to redo.
  `Stage2ConsumerMode` already solved this for residue claims; the base class
  never got the equivalent.
- **Fix** (`lib/submission_queue.py`): `attach_work_completion(work_id,
  client_id)` finds the newest queued result for the assignment and hangs a
  `{"action": "work_complete", ...}` chain off it; `_run_completion_chain`
  dispatches that to `_chain_work_complete` (transient failure → standalone
  `work_complete` item; 404 → dropped, the assignment already expired). It
  attaches to the *newest* matching result because a `p1` assignment submits
  pm1 and pp1 separately, and declines outright if **any** result of that
  assignment already carries a chain (stage 1's residue upload owns that slot
  and abandons deliberately). The rewrite goes through `_rewrite_item()`
  (tmp + `os.replace`): a truncating in-place write that died midway would turn
  the only copy of a multi-hour result into unparseable JSON that every future
  drain skips. Ordering and scanning are shared via `_iter_result_items()`,
  which sorts by the microsecond-stamped filename rather than `st_mtime` — no
  `stat()` to race a concurrent drain, and no ties.
- **Fix** (`lib/work_modes/base.py`): `cleanup_on_failure()` holds the
  assignment only for `SubmissionFailedError` (raised by the work loop's submit
  step alone), not for execution errors or Ctrl+C — t-level mode submits per B1
  batch, so an unrelated queued result for the same `work_id` is common, and
  holding on a crash would later mark a partially-executed assignment complete.
  The server's assignment deadline (`timeout_days` in `ecm_work.py`, with
  B1-based defaults for ECM) is the backstop.
- **Fix** (`lib/submission_queue.py`): `_discard_chained_followups()` (was
  `_release_chained_work()`) queues a `work_abandon` when a chained result is
  discarded (permanent rejection, or the age cap). The chain is the only thing
  that releases a held assignment, so dropping it silently would pin the
  composite until expiry and eat into the server's `max_work_items_per_client`
  (12) quota.
- **Note**: the result submits fine either way — the server's `abandon_work`
  only sets `status='failed'`, and `_resolve_composite`/`_effective_work_id`
  look the assignment up by id without filtering on status. The bug costs
  duplicated CPU, not data.
- **Tests**: `tests/test_submission_queue.py` (`TestAttachWorkCompletion`,
  `TestChainedWorkCompletion`), `tests/test_work_modes.py`
  (`TestCleanupOnFailure`).

### Hold-on-Submission-Failure Extended to Every Mode (2026-08)
Follow-up review of the entry above: the hold was wired into exactly one of the
paths that needed it, and the discard path only knew about work assignments.

- **T-level mode never reported a failed submission** (`lib/work_modes/standard.py`):
  t-level mode — the default for `ecm_client.py` — submits per B1 batch inside
  `run_tlevel_v2`, and `submit_results()` returned `True` whenever
  `curves_run > 0`. A queued batch therefore looked like success: `complete_work()`
  marked the assignment done with **zero t-level progress recorded**, and
  `/ecm-work` handed the same composite (`current_t < target_t`) straight back
  out. `FactorResult.submission_failed` (set by `run_tlevel_v2` and by
  `execution_engine.run_pipelined`, carried through `BatchResult`) now makes
  `submit_results()` return `False`, which raises `SubmissionFailedError` and
  holds the assignment.
- **Stage 1 abandoned despite a queued result** (`lib/work_modes/stage1_producer.py`):
  its `cleanup_on_failure()` override never consulted the queue, so a multi-hour
  GPU batch released its composite even with the result and residue safely
  queued. It now holds on `SubmissionFailedError` when
  `has_pending_result_for_work()` is true. Stage 1 can't use
  `attach_work_completion()` (its result already carries the `residue_upload`
  chain), so the chain itself carries `work_id` and `_run_completion_chain`
  completes the assignment after the residue upload. Its abandon-failure path
  also queued a `work_complete` where every other mode queues a `work_abandon`.
- **Adaptive stage 2 abandoned unconditionally** (`lib/work_modes/adaptive.py`):
  the `_current_mode == 'stage2'` branch skipped the `has_pending_result_for_residue()`
  hold that `Stage2ConsumerMode` has, releasing the residue for another client
  to redo hours of stage 2 while the chained `complete_residue` fired against a
  claim this client no longer held.
- **Discarded results left residue claims held** (`lib/submission_queue.py`):
  the discard path only handled `work_complete` chains, so a dropped stage-2
  result left the residue `claimed`, blocking the whole composite because
  `ecm_work.py` excludes composites with claimed residues. Current default claim
  durations are one, two, or five days by B1; an expired claim still waits for
  admin cleanup or an explicit release. `_discard_chained_followups()` now covers
  all three chain shapes, and
  also deletes the preserved stage-1 residue copy (hundreds of MB with nothing
  left referencing it).
- **"Duplicate" rejections abandoned work that had landed**: `Duplicate` /
  `already exists` / `checksum matches` mean the server already has the result,
  so the held assignment is now **completed** rather than abandoned; `not found`
  / `not claimed by client` still abandon.
- **Retry cap was measured in polls, not time**: 200 attempts sounds generous,
  but the work loop drains the queue on every 30-second no-work poll, so an
  outage burned through it in ~2 hours and destroyed the very result the hold
  existed to protect. Discard is now age-based (`MAX_QUEUE_ITEM_AGE`, 7 days —
  longer than the default residue claim durations), with `MAX_QUEUE_ATTEMPTS`
  as a fallback only for items with no usable `created_at`.
- **`drain()` still truncated in place**: the attempt bump re-opened the file
  with `open(filepath, 'w')` on every cycle — the exact hazard `_rewrite_item()`
  was added to avoid, run hundreds of times per outage. It goes through
  `_rewrite_item()` now.
- **Cross-process safety**: the documented decoupled two-stage setup runs two
  clients from the same directory sharing `data/queue` with no locking, so a
  drain in one process could unlink a result between the other's read and its
  `os.replace` — resurrecting an accepted result for every future drain to
  re-POST. Every read-modify-write now runs under `_locked_item()` (per-file
  `flock` + an `st_nlink` check after acquiring it); `attach_work_completion()`
  takes it non-blocking and declines (falling back to abandoning) rather than
  waiting on a drain.
- **Robustness**: `_iter_result_items()`/`_get_queue_files()` skip files whose
  top-level JSON isn't an object and tolerate `UnicodeDecodeError` (both escaped
  into the work loop before); `_rewrite_item()` catches any exception, not just
  `OSError`, so a serialization error can't unwind through `cleanup_on_failure`;
  stray `*.json.tmp` sidecars (killed mid-rewrite, matched by no glob) are
  cleaned up at drain start once they're an hour old.
- **Tests**: `tests/test_submission_queue.py` (`TestDiscardedChainCleanup`,
  `TestStage1ChainCompletesWork`, `TestQueueFileRobustness`,
  `TestConcurrentDrainSafety`), `tests/test_work_modes.py`
  (`TestStage1CleanupOnFailure`, `TestAdaptiveStage2CleanupOnFailure`,
  `TestTLevelSubmissionFailure`). `MockWrapper.submission_queue` is now
  `Mock(spec=SubmissionQueue)` — unspecced, it kept the cleanup tests passing
  after a rename that broke the real client.

### Aliquot Terms Reconciled with Tracker/FactorDB Before Factoring (2026-07)
- **Problem**: only the `--resume-factordb` resume term used FactorDB's known
  factors; every later term was factored from local trial division (10^7)
  alone. FactorDB trial-divides deeper, so the tracker registered a smaller
  cofactor with the ECM server than the wrapper worked on — every ECM t-level
  submission for the term failed (unknown composite → server's slow ancestry
  scan → 30s read timeouts → a permanently unsubmittable entry queued in
  `data/results/`), and ECM re-found factors FactorDB already knew.
- **Fix**: `factor_term()` reconciles each term with the tracker/FactorDB
  before factoring (see Aliquot Tracker Integration above), and
  `submit_payload_to_endpoints()` (`lib/base_wrapper.py`) no longer enqueues a
  result when every endpoint rejected it permanently (404 →
  `ResourceNotFoundError`); mixed transient/permanent failures still queue.

### Stage-1 Residue Preserved on Result-Submission Failure (2026-07)
- **Problem**: If the `/submit_result` call for a stage-1 batch failed transiently
  (server down/deploy), `submit_stage1_complete_workflow()` **deleted the residue
  file** even though the result was queued for retry. The queued result then had
  no residue to link, and the server re-handed the same composite → a multi-hour
  GPU batch was redone from scratch.
- **Fix** (`lib/stage1_helpers.py`): on a no-factor stage-1 submit, attach a
  `{"action": "residue_upload", ...}` completion chain to `submit_result()`. When
  the queued result is retried and returns its `attempt_id`, the preserved residue
  is uploaded and linked. The redundant `abandon_work(submission_failed)` was
  removed — the work loop's `cleanup_on_failure` already releases the assignment.
- **Fix** (`lib/submission_queue.py`): `enqueue_result()` copies the residue into
  the queue (`_preserve_chain_residue`) so it survives local cleanup; a successful
  result drain runs the chain via `_run_completion_chain` → `_chain_residue_upload`
  (upload with the returned `attempt_id`; transient failure re-queues a standalone
  `residue_upload`; 4xx drops it). Stage-2's existing `residue_complete` chain is
  the default branch, unchanged.

### Residue Upload Permanent-Failure Handling (2026-06)
- `lib/api_client.py`: `upload_residue()` raises `PermanentUploadError` on any
  non-duplicate **4xx** (composite factored, stage-1 attempt gone, invalid file).
  **5xx** still returns `None` (transient → retry). Duplicate-400 returns the
  `{"already_uploaded": True}` success dict.
- `lib/submission_queue.py`: `_retry_item()` discards queue items on
  `PermanentUploadError` instead of retrying to the 200-attempt cap.
- `lib/ecm_executor.py`: direct stage-1 upload path skips queueing on a permanent
  rejection. See server-side fix in `server/CLAUDE.md`.

### Two-Stage ECM Improvements
- Exit code 8 (factor found) treated as success in stage 1
- Factor found in stage 1 correctly submits with `b2=0`
- Pipeline submits combined stage1 + stage2 execution time

### Residue File Handling
- `lib/residue_manager.py` auto-detects GPU (single-line) and CPU (multi-line) formats
- Checks first 5 lines for `METHOD=ECM; SIGMA=...; ...` pattern

### FactorDB Integration (aliquot_wrapper.py)
- 3 automatic retries with exponential backoff for transient errors
- All operations logged to `data/logs/ecm_client.log`

### Aliquot Sequence Factorization
- Miller-Rabin primality tests after trial division AND after ECM
- CADO-NFS failure detection prevents partial result submission
- Early termination when cofactor is already prime

### Aliquot Threshold Semantics + --small-method (2026-07)
- **Bug fix**: the ECM-pretest exit check used `siqs_threshold`, leaving
  `hybrid_threshold` entirely unused. Now: `--hybrid-threshold` = skip ECM
  pretesting below this many digits; `--siqs-threshold` = final-method selector
  (below → SIQS, at/above → CADO-NFS). Defaults (both 100) behave as before.
- **`--small-method {siqs,ecm}`** (default siqs): with `ecm`, cofactors below
  `siqs_threshold` are factored to completion with GMP-ECM instead of YAFU
  SIQS — for platforms without YAFU (macOS). `_ecm_factor_completely()`
  targets t = ceil(digits/2)+2 (past the largest possible smallest factor),
  escalating +5 per empty pass; honors tracker sync/upload and Ctrl+C.
- ECM factor recording now appends one entry per division so p^k passes the
  final product-vs-n verification (was: recorded once, divided k times).

### Pipeline Batch Processing
- No results submitted when stage 2 fails
- `None` return from stage 2 means "no factor found" (success), not failure
