# Server CLAUDE.md

Implementation details for the ECM coordination server. See also the [root CLAUDE.md](../CLAUDE.md) for project overview and dev commands.

## Refactoring Documentation

**IMPORTANT:** The server codebase underwent significant refactoring (Phase 1 & 2) on 2025-10-21:

- **[REFACTORING_GUIDE.md](./REFACTORING_GUIDE.md)** - Complete migration guide with examples
- **[REFACTORING_QUICK_REFERENCE.md](./REFACTORING_QUICK_REFERENCE.md)** - Quick lookup for new patterns

**Key changes:**
- Unified service architecture with dependency injection
- Centralized error handling and calculation utilities
- All routes use dependency injection (no module-level singletons)

**If you're adding new routes or services, follow the patterns in the refactoring guide.**

## Server Structure

- **Main application**: `app/main.py` - FastAPI app setup and middleware
- **Configuration**: `app/config.py` - Environment settings with Pydantic
  - `RESIDUE_STORAGE_PATH`: Directory for storing residue files (default: `data/residues`)
- **Database setup**: `app/database.py` - SQLAlchemy engine and session
- **Models**: `app/models/*.py` - Database table definitions
- **API schemas**: `app/schemas/*.py` - Request/response validation
- **API routes**: `app/api/v1/*.py` - Core API endpoints (submit, work, stats, factors, residues)
- **Admin routes**: `app/api/v1/admin/*.py` - Modular admin endpoints
  - `dashboard.py` - Admin dashboard and summary stats
  - `composites.py` - Composite upload, bulk operations, CRUD
  - `work.py` - Work assignment management
  - `projects.py` - Project organization
  - `maintenance.py` - T-level recalculation utilities
- **Services**: `app/services/*.py` - Business logic layer
  - `composite_manager.py` - Composite CRUD, bulk loading, updates
  - `composites.py` - Core composite operations
  - `factors.py` - Factor validation and management
  - `t_level_calculator.py` - ECM t-level calculations (excludes superseded attempts)
  - `t_level_library.py` - In-process t-level calculation via the `t-level` package, cached (see T-Level Calculation)
  - `residue_manager.py` - Residue file storage, parsing, and lifecycle management
  - `group_order.py` - Elliptic curve group order calculation using PARI/GP
- **Utilities**: `app/utils/*.py` - Shared utilities
  - `serializers.py` - Database model to API dict conversion
  - `query_helpers.py` - Reusable database query patterns
  - `html_helpers.py` - Template formatting and HTML escaping
- **Templates**: `app/templates/` - Jinja2 HTML templates
  - Render with `templates.TemplateResponse(request, "name.html", {...})`.
    Starlette 1.x made `request` the first positional parameter; the old
    `TemplateResponse("name.html", {"request": request, ...})` form raises at
    runtime. Do not put `"request"` in the context dict — starlette injects it.
    `tests/test_html_pages.py` renders every page to catch this.
  - `base.html` - Shared CSS and layout
  - `admin/` - Admin dashboard templates
  - `public/` - Public dashboard templates
  - `components/` - Reusable UI components
- **Migrations**: `migrations/` - Alembic database migrations

### Middleware Architecture Layers
```
┌─────────────────────────────────────────────────────────────┐
│                   ECM Coordination API                     │
├─────────────────────────────────────────────────────────────┤
│                      Core Endpoints                        │
│  /composites  /submit  /work  /residues  /admin  /stats    │
├─────────────────────────────────────────────────────────────┤
│                   Minimal Services                         │
│  WorkAssignment  TLevelCalculation  ResidueManager  Dash   │
├─────────────────────────────────────────────────────────────┤
│                   Simplified Models                        │
│  Composites  ECMAttempts  Factors  ECMResidues  Clients    │
├─────────────────────────────────────────────────────────────┤
│                    PostgreSQL Database                     │
└─────────────────────────────────────────────────────────────┘
```

## Database Schema

Essential tables for ECM coordination:

### composites
Numbers with t-level progress: `id`, `number`, `digit_length`, `target_t_level`, `current_t_level`, `prior_t_level`, `is_prime`, `is_fully_factored`, `priority`
- `prior_t_level`: Work done before import (starting point via `-w` flag)
- `current_t_level`: True combined t-level from prior + new work
- T-levels are logarithmic/probabilistic, not additive (t40 + t40 ≈ t41, not t80)

### ecm_attempts
Individual ECM curve attempts with B1/B2 parameters and parametrization (0-3)
- `parametrization`: 1 = Montgomery (CPU default), 3 = Twisted Edwards (GPU default)
- `superseded_by`: Links stage 1 attempt to stage 2 that replaced it
- `b2`: Can be NULL (GMP-ECM default) or 0 (stage 1 only)

### ecm_residues
Stage 1 residue files for decoupled two-stage ECM:
- `composite_id`, `stage1_attempt_id`: Links to composite and stage 1 attempt
- `b1`, `parametrization`, `curve_count`: Parsed from residue file
- `storage_path`, `file_size_bytes`, `checksum`: File storage metadata
- `status`: 'available', 'claimed', 'completed', 'expired'
- `claimed_by`, `claimed_at`, `expires_at`: Lifecycle tracking

### factors
Discovered factors with discovery methods:
- `sigma`: Sigma value that found this factor (for reproducibility)
- `group_order`: Calculated elliptic curve group order (via PARI/GP); p-1 or p+1 for P-1/P+1 factors
- `group_order_factorization`: Prime factorization of the group order
- Both are filled after `/submit_result` commits, by a background task
  (`fill_group_orders()` in `app/services/factors.py`), not under the composite's
  row lock. They are NULL for a moment after the response, and stay NULL if
  PARI/GP fails or the process dies before the task runs. Nothing retries
  automatically: `scripts/backfill_group_orders.py [--days N] [--apply]`
  recalculates them (dry run by default). Factors of a few digits always fail
  (the curve is degenerate mod such a small prime).
- An ECM factor's group order uses the parametrization from its own sigma
  prefix (`"1:123"`) when it has one, else the submission's.

### Other tables
- `work_assignments`: Active work assignments to clients
- `clients`: Registered client information and capabilities
- `projects`: Optional organizational structure for campaigns

## Security Features

- **Admin authentication**: All admin endpoints require API key via `X-Admin-Key` header
- **Timing attack protection**: Constant-time key comparison using `secrets.compare_digest()`
- **Submission validation**: Only composites already in database can receive ECM results
- **File upload limits**: 10 MB maximum on bulk upload endpoints
- **Input validation**: UTF-8 encoding validation, Pydantic schema validation (including B1/B2 bounds on submissions; see T-Level Calculation)
- **Error sanitization**: Generic error messages to clients, detailed logging server-side
- **SQL injection protection**: SQLAlchemy ORM with parameterized queries
- **XSS protection**: Jinja2 auto-escaping with explicit `esc()` for HTML output

## Server API Endpoints

### Composite Management
- Bulk upload via CSV/text file (`/admin/composites/upload`)
- Structured upload with metadata (`/admin/composites/bulk-structured`)
- Can update existing composites: `current_composite`, `priority`, `is_fully_factored`, `is_prime`, `has_snfs_form`, `snfs_difficulty`

### Work Assignment
- `GET /ecm-work` - Request ECM work assignment
- `POST /work/{work_id}/complete` - Mark work complete
- `DELETE /work/{work_id}` - Release/abandon work

`/ecm-work` and residue claims share `ECM_CLAIM_TIMEOUT_TIERS` in
`app/constants.py`: one day below B1=850e6, two days from 850e6, five days from
2.9e9. `/ecm-work` records the B1 the client starts at and times the claim
from it: `requested_b1` (the client's `--b1`) when given, else
`get_next_step_b1()`, the B1 for the next whole t-level above current. That
is the first step of a t-level climb, and with `stage1_only` (sent by
`--stage1-only` and `--one-batch`) it is at least `MIN_BATCH_B1` (250,000),
as the client's one-batch modes pick. B2 and curves are the client's
choice, so the assignment stores `b2=None` and `curves_requested=0` (shown
as "Default" and a dash). Until 2026-12 a server "suggestion"
(`suggest_next_ecm_parameters`, since removed) was stored and timed instead:
it never exceeded B1=86e6, so `--standard [--gpu]` claims got one day even at
850e6 and 2.9e9, and the dashboards showed its made-up B1, B2 and curves.
The assignment's `curves_completed` is only written by
`PUT /work/{id}/progress`, which no client calls; a report there restarts
the claim at now + the B1's tier (`estimated_time_minutes` with no curve
count), never shortening it. `requested_b1` is capped at `MAX_B1` (10^15,
as submissions are), since it is stored in a BIGINT. `timeout_days`
is optional and remains an exact override when present (including older clients'
one-day value). Renewal: an accepted ECM `/submit_result` carrying an active
assignment's `work_id` (same client) restarts its claim at now + the tier for
the submitted B1, never shortening it (`_extend_assignment_on_progress()` in
`app/api/v1/submit.py`). Clients that submit as they go (t-level mode per
step, GPU t-level per batch) keep their claim for as long as they make
progress; before 2026-12 a 40 h GPU step held a 24 h claim.
P-1/P+1 assignment defaults remain one day.

### P-1/P+1 Work (2026-02)
- `GET /p1-work` in `app/api/v1/ecm_work.py`
  - Query params: `client_id`, `method` (pm1/pp1/p1), `priority`, `min_target_tlevel`, `max_target_tlevel`, `work_type`
  - Returns: `work_id`, `composite`, `pm1_b1`, `pp1_b1`, etc.
- Server calculates B1 one step above target t-level
- Filters out composites that already have PM1/PP1 at the required B1 level
  - Uses SQL `NOT EXISTS` subqueries against `ecm_attempts` (partial index `ix_ecm_attempts_p1_coverage`)
  - Walks `ix_composites_p1_work` from the lowest target, so the cost grows with the number of already-covered composites at the low end (13,370, ~30 ms, in the 2026-11-16 dump)
  - No `ecm_progress < 1.0` filter — PM1/PP1 valuable even after ECM target reached
- Skips busy composites exactly like `/ecm-work` (shared `_exclude_busy_composites`):
  active work assignments **and** pending residues (`available`/`claimed`).
  A factor found by P-1 doesn't stop a stage 2 worker that already holds the
  residue: factored composites are only skipped for *new* claims
  (`get_available_work`/`claim_residue`), and the residue itself is expired
  only when an admin runs `cleanup_factored_composites`. So P-1 there would
  just race that worker
- B1 lookup: `get_b1_above_tlevel()` in `app/constants.py`

### Residue Endpoints (`app/api/v1/residues.py`)
- `POST /residues/upload` - Upload stage 1 residue file
- `GET /residues/work` - Request stage 2 work
- `GET /residues/{id}/download` - Download residue file
- `POST /residues/{id}/complete` - Mark complete, supersede stage 1
- `DELETE /residues/{id}/claim` - Release residue claim

### Multi-Factor Batch Submission
- `factors_found` list in `ResultsSchema` (`app/schemas/submit.py`)
- Server processes all factors BEFORE updating composite state
- Factors divided out sequentially from a running cofactor
- Skips factors that don't divide (handles composite factors gracefully)

## T-Level Calculation

`TLevelCalculator.get_current_t_level_from_attempts()` totals the curves in
each `(B1, B2, parametrization)` class. It then computes the t-level with one
of two backends, chosen by `T_LEVEL_BACKEND` in `app/config.py`.

### `library` backend (default since 2026-11)
`app/services/t_level_library.py` calls the `t-level` package (1.0.0, from
PyPI, pinned in `requirements.txt`) in-process. The package is imported on
first use, so the `binary` backend never loads it.
- **Cache:** the package's one expensive function,
  `get_ecm_success_probs(b1, b2, param)`, is cached for the life of the
  process. A recalculation over known classes takes about 1 ms. Spawning the
  binary used to cost 200–1,400 ms, inside the submit transaction. At import,
  the module checks that the package's own calls go through the cache, and
  treats the package as unavailable if they don't.
- **Equivalence:** results match the deployed 0.9.6 binary on every production
  input checked, including `-w` and the 3-decimal rounding.
  `tests/test_t_level_library.py` pins the binary's outputs. The two versions
  differ only on degenerate input no server path produces: for `1@2`, 0.9.6
  crashes and 1.0.0 returns t0.000.
- **Locking:** every call holds one lock, because the package shares a single
  SQLite cursor.
- **Memory:** after every calculation, every package `functools.cache` that
  holds anything is cleared; only the probability vectors are kept. Left
  alone, the caches grew RSS by about 200 MB over production's ~510 classes.
  Cleared, the package adds about 25 MB.

### `binary` backend
Pipes a curve string to `bin/t-level`, a PyInstaller build of `t-level` 0.9.6.
This was the behaviour before 2026-11.
- It is kept for rollback: set `T_LEVEL_BACKEND=binary`.
- It is also used automatically if the package fails to import, or if its
  probability database raises `sqlite3.Error`. Other library exceptions
  depend on the input, and the binary would fail the same way, so they are
  not retried.

### Param 4 (twisted Edwards Z/6, 2026-12)
`-param 4` comes from the GMP-ECM `gpu-stage1-dynamic` branch
(gchilders/gmp-ecm c1dea92), where it is the `-gpu` default. `t-level` 1.0.0
cannot model it: the grammar accepts 4, but rho has no smoothness correction
for it (ZeroDivisionError), and the probability table has no rows for it.
`t_level_library` supplies the model in its cached `success_probs` wrapper
(`_edwards_z6_probs`). rho applies the correction only as
`N = 10^(d-0.5)/correction`, so param 4 at d digits equals param 0 (correction
1) at `d - log10(1.268)`, where 1.268 is GMP-ECM's measured
`EXTRA_SMOOTHNESS_EDWARDS_Z6`. A test checks this against rho with the
constant swapped in. Param 4 needs about 0.81x the curves of param 3 (7,299
for t50 at B1=43M, against 9,009). The `binary` backend can't model it and
credits param-4 classes as param 0, about 3.5% low, with a warning. Group
orders are skipped for param 4: `FindGroupOrder` has no construction for it,
and it used to fall back to param 3, which stored a wrong order. Submissions
accept 0-4 (schema, sigma prefix, per-factor sigma). `GET /residues/work`
hands out `PARAM=4` residues only when the client sends
`supports_param4=true`: a GMP-ECM without param 4 can't rebuild those curves,
and older clients never send the flag.

### Failures and priors
- **Failure:** a failed calculation returns `None`. `recalculate_composite_t_level`,
  and the maintenance recalculations then keep the composite's existing
  `current_t_level`. (Before 2026-11, failures wrote the
  prior t-level, which erased recorded progress.)
- **Priors outside 5–100:** the CLI's `-w` only accepts 5–100. For a prior
  outside that range, the calculator works out the attempts alone and stores
  max(attempts, prior); a prior below 5 is negligible work. (Before 2026-11,
  only the prior was kept and all ECM work was discarded.)
- **Submit bounds:** `ParametersSchema` (`app/schemas/submit.py`) limits `b1`
  to 0–1e15 and `b2` to 0–2^63−1, the BIGINT range, so a submission cannot
  store a class that fails every later recalculation. `b2 = -1`, the client's
  "GMP-ECM default" sentinel, is stored as `None`.

### Recalculating specific composites
`scripts/recalculate_t_levels.py IDS_FILE [--apply]` runs the submission's
recalculation for each listed composite. Each composite gets its own
transaction and holds the composite row lock. It changes only
`current_t_level`. The default is a dry run. The image does not contain
`scripts/`, so `docker cp` the script into `/app` first (see its docstring).
Use this on production, never the recalculate-all endpoint (hours there).

Every path computes a composite's t-level with
`TLevelCalculator.calculate_composite_t_level()`. That covers submissions,
the scripts, the single-composite button, `POST
/admin/composites/calculate-t-levels` and the background recalculate-all. It
counts unsuperseded ECM attempts, partial-supersession leftovers and
`prior_t_level`. Before 2026-11-24 the two bulk admin paths skipped
leftovers and lowered composites with a partial stage 2.

## Recent Server Bug Fixes

### Max-Effort Review Fixes (2026-12-23)
- **Migrations run before the old container stops.** `deploy.yml` builds, then
  runs `alembic upgrade head` in a one-off container with
  `lock_timeout=30s`, then replaces the container (`--force-recreate`, so a
  deploy that only rotates a secret still restarts the process, which reads
  secrets once). Before, it stopped the API
  first, and a migration waiting on an open transaction (a `pg_dump`, an idle
  psql session) kept it down for as long as that lasted. A failed migration,
  or a database at a revision the code lacks, now ends the deploy with the old
  version still serving. **So every migration must work with the code before
  it**: add a column or index before the code uses it, and remove one only
  after the code has stopped using it. Rolling back past a migration:
  `PRODUCTION_DEPLOY.md`, "Rollback Procedure".
- **Indexes declared in the models.** `ix_composites_current_composite` (hash),
  `ix_ecm_attempts_composite_id` and `ix_factors_composite_id` existed only in
  migrations, so autogenerate proposed dropping them. `alembic check` against
  a migrated PostgreSQL database now reports no differences; run it after a
  model change. PostgreSQL-only indexes use `.ddl_if(dialect='postgresql')`
  so `create_all` in the SQLite tests skips them.
- **`ix_composites_progress_ranking`** (`b4d8f2a6c0e1`) replaces
  `ix_composites_ecm_progress`, which could not serve the lists' `ecm_progress
  DESC NULLS LAST` order. `POST /composites/top-progress` also reads project
  names in one query (`get_project_names()` in `app/utils/query_helpers.py`)
  instead of two per composite: at `limit: 1000`, 2,001 statements and 2.1 s
  became 3 statements and 74 ms on the production copy.
- **Deleting a composite in a project** returned 500 (the `project_composites`
  foreign key). `delete_composite()` now removes its project links; the
  projects stay.
- **Bulk uploads** (`bulk_load_composites()`): each item runs in its own
  savepoint. Before, one item the database rejected broke the session, and
  the whole upload was lost with a generic 400. A unique violation is retried
  once (an overlapping upload that committed the same number). If the database
  rejects items and nothing is stored, the endpoint returns 400 naming them;
  otherwise the rejected items are listed in `errors` with HTTP 200, as invalid
  numbers already were.
- **Stable paging:** the testing-status, inactive and recently added lists and
  both factor lists end their sort with `id`. Tied rows otherwise moved between
  pages (12,246 of 99,065 composites never shown on testing-status). Attempts,
  work assignments and residues never share a `created_at` (one row per
  transaction), and an `id` key there turns deep pages into full sorts, so
  those lists are unchanged.
- **Input limits match the columns** (`app/constants.py`): `client_id` 255 on
  every endpoint that stores one, curve counts 0 to 2^31−1, `program` 50.
  `program_version` is truncated to 50 rather than rejected. `factor_found` is
  digits only, up to 2,000 (it is stored as sent when `factors_found` is also
  given, and a longer value would stop the `a7d3e9b1c5f2` downgrade rebuilding
  its index). Each used to pass validation and then fail with a 500.
- **Migration helpers:** `_drop_if_invalid` returns early under `alembic
  --sql`, which used to crash, and `f6204945eb74`'s downgrade now drops an
  invalid leftover before rebuilding.
- **`estimated_time_minutes`** is one day for `pm1`, `pp1` and `p1`, the
  `/p1-work` claim (`DEFAULT_P1_CLAIM_TIMEOUT_DAYS`); combined `p1`
  assignments reported 30 minutes.
- **Work timeouts are bounded:** `timeout_days` is 1–14 on `/ecm-work` and
  `/p1-work` (`MAX_WORK_TIMEOUT_DAYS`), and an admin reservation's
  `duration_hours` 1 to ten years. `/p1-work?timeout_days=0` created
  assignments that were already expired: the per-client quota skipped them
  while the busy filter still blocked their composites, so one
  unauthenticated client could reserve the whole pool. Huge values were a 500.
- **Client IPs from proxy headers must parse as addresses**
  (`app/rate_limit.py`). The leftmost `X-Forwarded-For` entry is whatever the
  client sent (nginx appends to it); anything else falls back to the next
  header, then the connection's address. A long value failed the submission
  (`client_ip` is VARCHAR(45)) and chose the client's rate-limit identity.
- **`factor_found: ""` is stored as NULL.** Stored as `""`, it counted as a
  found factor, so a stage-2 attempt with no curves could complete a residue
  and supersede its stage 1. `completion_rejection_reason()` also treats the
  `""` rows stored before this (two in the 2026-11 copy) as no factor.

### Residue Stage-1 Link Validation (2026-11)
- **Problem**: Completing a residue supersedes its `stage1_attempt_id`, and
  upload never checked that link. Production had 10 bad links. Five came from
  2026-03/04 uploads linked to January attempts of unrelated composites;
  their completions took credit from those composites. The other five
  appeared when two aliquot sequences merged: the two composites shared a
  `current_composite`, the stage-1 submit went to the work_id's composite, and
  the upload's lookup by value picked the other one.
- **Fix (upload, `store_residue_file`)**: when a stage-1 attempt is given, it
  pins the composite. The residue's N must be that composite's
  `current_composite` or `number`. The attempt must be stage-1 only (B2 = 0),
  at the residue's B1, and not already superseded. Otherwise the upload gets a
  400 and the client discards it. All 91,578 good links in production satisfy
  these rules. The superseded check runs after the duplicate check, so a
  retried upload still gets "Duplicate residue". Uploads with no link use the
  old lookup unchanged.
- **Fix (completion, `complete_residue`)**: a stage-1 attempt on another
  composite, or one already superseded by a different attempt, is left alone
  and a warning is logged. This covers residues stored before the upload check
  existed.
- **Tests**: `TestStage1LinkValidation` and `TestCompletionLeavesBadLinksAlone`
  in `tests/test_residue_autocomplete.py`.

### FastAPI/Starlette Security Upgrade (2026-07)
- **Why**: `pip-audit` reported 24 advisories against `requirements.txt`. The
  reachable ones were multipart-parsing DoS (unbounded part counts, negative
  `Content-Length` read-until-EOF, unbounded buffering of non-file form fields)
  against `/api/v1/residues/upload`, which takes an `UploadFile` behind only an
  `X-Client-ID` header on a 1 GB droplet.
- **Upgrade**: fastapi 0.104.1 → 0.140.0, starlette 0.27.0 → 1.3.1,
  pydantic 2.5.3 → 2.13.4 (fastapi ≥0.140 requires ≥2.9), pydantic-settings,
  slowapi 0.1.9 → 0.1.10, python-multipart 0.0.6 → 0.0.32, jinja2 3.1.2 → 3.1.6.
  The `httpx<0.28` cap is gone (it existed for starlette 0.27's TestClient).
  `starlette` is now pinned directly — fastapi only floors it at `>=0.46.0`,
  below several of the fixes.
- **Code change**: all 15 `TemplateResponse` call sites migrated to the
  `(request, name, context)` signature (see Templates above).
- **Test gap this exposed**: nothing rendered a template or posted multipart,
  so both breakages would have reached production with a green suite. Added
  `tests/test_html_pages.py` (renders all 15 pages) and
  `tests/test_residue_upload_multipart.py` (real multipart upload, byte-exact
  round trip). Result: `pip-audit` reports no known vulnerabilities.
- **CI**: `.github/workflows/audit.yml` runs `pip-audit --strict` weekly by
  cron, and on pushes/PRs **that touch `server/requirements.txt`** (it is
  paths-filtered, so most PRs skip it; the cron is what catches newly published
  advisories against unchanged pins). `.github/workflows/test.yml` runs the
  suite on pushes/PRs touching `server/**`, and `deploy.yml` calls it via
  `workflow_call` with `needs: test`, so a deploy cannot ship a red suite.
  Both use Python 3.11 to match `server/docker/Dockerfile` -- the dependency
  tree resolves per Python version, and CI installs fresh from
  `requirements.txt`, so it exercises the set the image gets rather than
  whatever a long-lived local venv happens to hold.

### Duplicate Work Assignment Race (2026-07)
- **Problem**: Two `/ecm-work` requests 16 ms apart were both assigned the same
  composite (two GPU stage-1 producers in lockstep). Under READ COMMITTED the
  NOT EXISTS exclusion of busy composites is evaluated against the statement
  snapshot; `FOR UPDATE SKIP LOCKED` only helps while the competing transaction
  still *holds* the row lock. If request A commits mid-way through request B's
  SELECT, A's `work_assignments` INSERT is invisible to B's snapshot, A's row
  lock is already released, and the composite row itself was never modified so
  no EvalPlanQual recheck fires — B assigns the composite again.
- **Fix (code)**: `pick_and_lock_composite()` (`app/services/work_assignment.py`) —
  after locking the candidate, re-check active assignments (and pending
  residues for `/ecm-work` and `/p1-work`) with *fresh statements*. Every assignment writer
  holds the composite row lock until commit, so once we hold the lock a fresh
  snapshot is guaranteed to see a committed competitor; on conflict move to the
  next candidate. Used by `/ecm-work` and `/p1-work` (the legacy `GET /work`,
  which also used it, was removed in 2026-11);
  the admin manual reservation takes a plain `FOR UPDATE` on the composite row
  so every assignment writer upholds the invariant.
- **Fix (schema)**: partial unique index
  `uq_work_assignments_one_active_per_composite` on
  `work_assignments (composite_id) WHERE status IN ('assigned','claimed','running')`
  (migration `e5b1c9d7a2f4`) — at most one active assignment per composite,
  regardless of code path. Insert sites catch the unique violation and fail
  soft ("no work" for clients; 409 for the admin manual reservation).
- **Tests**: `tests/test_work_assignment_race.py`

### Residue Upload for Stale Composites (2026-06)
- **Problem**: Uploading a residue whose `stage1_attempt_id` had been deleted
  (composite factored/cleaned up) violated the FK at `flush()`. The `IntegrityError`
  fell into the generic `except Exception` and surfaced as an opaque, retryable
  **500 "Failed to store residue file"** — clients retried it endlessly.
- **Fix** (`app/services/residue_manager.py:store_residue_file()`): reject up front
  with `ValueError` (→ 400) when the composite is already fully factored, or when
  the referenced `stage1_attempt_id` no longer exists.
- **Safety net** (`app/api/v1/residues.py:upload_residue()`): explicit
  `IntegrityError` handler returns **409** for the validate→insert race, instead of
  a 500. The generic 500 now only fires for genuinely unexpected errors.
- **Client side**: 4xx upload rejections now raise `PermanentUploadError` and are
  discarded from the submission queue rather than retried (5xx stays transient).
  See `client/CLAUDE.md`.

### Server-Side Residue Validation (2026-01)
- Factor found: Always accepted
- No factor: Must complete at least 75% of assigned curves
- Invalid completions: rejected (400) with the claim left in place; it
  can be explicitly released, or released after its deadline by the admin
  cleanup action via `cleanup_expired_claims`, rather than in the same
  transaction (the rejection rolls that transaction back, so an in-band
  release would be undone while the response claimed success)
- Default claim durations are defined in `app/constants.py` from the actual
  residue B1. Explicit `claim_timeout_hours` values remain exact overrides;
  older clients requesting 24 hours do not opt into the new defaults. Existing
  claims retain their deadlines, and there is no automatic renewal or cleanup.
- Implementation: `app/services/residue_manager.py:complete_residue()`

### Testing Status Page Improvements
- Server-side pagination: 200 per page, ~0.5s load (was 10+ seconds)
- Server-side filtering: T-level range, priority threshold, SNFS difficulty
- Eliminated N+1 query problem with aggregated GROUP BY query

### Dashboard Improvements
- Group order display on composite details page
- Deduplicated factors in work summary (sorted numerically)
- Multi-factor indicators: `[+N more]` badge in attempts tables
- Delete button with confirmation on admin composite details
- No page refreshes itself (the timers were removed in 2025-11)

### Dashboard Queries (2026-11)
- `get_aggregated_attempts()` (`app/utils/query_helpers.py`) lists the most
  recently worked composites. Without a filter it reads only the newest
  attempts (`_recent_composite_ids`, an index-only scan of
  `ix_ecm_attempts_created_composite`), doubling the window until it holds
  enough composites. With a `client_id`, `method`, `priority` or `project_id`
  filter it aggregates every matching attempt.
- Its detail rows are the newest `attempts_per_composite` attempts of each
  composite, and a `client_id` or `method` filter applies to the stats and
  detail rows as well. `with_total=False` skips the pagination count; the
  dashboards pass it, `/curves` does not.
- `/dashboard/p1-testing-status` counts, filters and pages in SQL: one
  grouped pass over the pm1/pp1 attempts (`ix_ecm_attempts_p1_coverage`)
  joined to the composites. The required B1 is
  `required_p1_b1_case()`, shared with `/p1-work`'s filter; it must stay in
  step with `get_b1_above_tlevel()`, which `/p1-work` uses for the assigned
  B1 (no `or 35.0` fallback, so a target of 0 means t20 everywhere).
- `/curves` and the P-1 page cap `offset` at `MAX_OFFSET` (10,000,000): it
  reaches SQL as a bigint, and larger values returned a 500.
- `tests/test_dashboard_queries.py` covers these and the combined counters.
- **Crawler load panel.** The public pages have no cache (PERFORMANCE_PLAN.md
  item 4b was skipped: in 2026-11 crawlers made about three quarters of
  ~800 requests a day, but the pages are cheap). `PublicTrafficMiddleware`
  (`app/services/traffic_monitor.py`) times every `/api/v1/dashboard/...`
  request, in memory, per minute for 24 hours, keyed by the matched route
  template (never the raw path; 404s count as `(unmatched)`). Handler time
  runs from arrival to the start of the response, summed over requests, so
  overlapping requests add up and slow clients' downloads do not count. The
  admin dashboard (via `get_traffic_monitor()`) shows the numbers, the top
  user agents and routes, and a warning banner when handler time reaches
  10% of the last hour, or 50% of a minute in the last hour that had at
  least 20 requests (so one request hitting the 60 s timeout does not warn).
  The counts are per process and reset on restart. A warning is the cue to
  revisit 4b.

### Memory Growth Log (2026-12)
- `MemoryWatchMiddleware` (`app/services/memory_watch.py`) logs a warning,
  "Memory grew N MB during METHOD 'path' (...)", whenever a request ends with
  the process's anonymous memory 50 MB or more above where it started. Anonymous
  memory is RssAnon + VmSwap, so pages swapped back in don't count. The
  line gives the status, request body size, duration and how many other
  requests overlapped (handlers share a thread pool, so the growth may belong
  to one of those). Memory a request frees before it ends is not seen.
- Why: from 2026-12-09 to 2026-12-10 the process held 250-400 MB for a day,
  and no log explained it (PERFORMANCE_PLAN.md item 7). Find the lines with
  `docker logs server-api-1 2>&1 | grep "Memory grew"`; a deploy replaces the
  container and its logs.
- It reads `/proc/self/status` twice per request (about 27 µs each) and passes
  requests straight through where that file is missing.
- The Dockerfile's `--limit-max-requests` is 100000 (about one restart a
  week), not 5000: the memory log showed no leak.
