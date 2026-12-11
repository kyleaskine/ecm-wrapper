#!/usr/bin/env python3
"""
Shared GMP-ECM command-line builder.

Single source of truth for constructing GMP-ECM command lines.
All call sites (ecm_executor, ecm_worker_process, stage2_executor)
delegate to build_ecm_command() to ensure consistent flag ordering
and B2 handling.

This is a standalone function (no class) so it remains pickleable
for multiprocessing workers.
"""
import subprocess
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Union


_gpu_stage2_cache: Dict[str, bool] = {}
_gpu_param4_cache: Dict[str, bool] = {}

# -param 4: twisted Edwards curves with torsion Z/6 (GMP-ECM gpu-stage1-dynamic,
# gchilders/gmp-ecm c1dea92). Smoother group orders than param 3: about 0.81x
# the curves per t-level. That build makes it the -gpu default where it can
# run, i.e. for inputs up to this many bits, and uses param 3 above.
GPU_PARAM4_MAX_BITS = 24572


def _usage_text(ecm_path: str) -> Optional[str]:
    """`ecm -h` output, or None if the probe could not run."""
    try:
        proc = subprocess.run([ecm_path, "-h"], capture_output=True, text=True,
                              timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout + proc.stderr


def gpu_param4_supported(ecm_path: str) -> bool:
    """Whether the GMP-ECM binary has -param 4 (twisted Edwards Z/6).

    Builds with it describe it in their usage text ("torsion Z/6"); the
    version string is unchanged (7.0.6). Cached like gpu_stage2_supported.
    """
    if ecm_path in _gpu_param4_cache:
        return _gpu_param4_cache[ecm_path]
    text = _usage_text(ecm_path)
    if text is None:
        return False
    supported = "torsion Z/6" in text
    _gpu_param4_cache[ecm_path] = supported
    return supported


def gpu_stage2_params(ecm_path: str) -> FrozenSet[int]:
    """Residue -param values GPU stage 2 batches: 3, and 4 on builds with it.

    Other parametrizations would run one curve at a time on a single core
    inside the GPU process, so callers send them to CPU workers.
    """
    return frozenset({3, 4}) if gpu_param4_supported(ecm_path) else frozenset({3})


def resolve_gpu_param(ecm_path: str, composite: Union[str, int],
                      pinned: Optional[int] = None) -> int:
    """The -param a GPU ECM stage 1 is expected to run, for planning.

    `pinned` (programs.gmp_ecm.gpu.param) wins. Otherwise 4 where the build
    has it and the input fits (the build's own -gpu default), else 3.

    A prediction only: unpinned runs leave -param to GMP-ECM
    (gpu_param_args), which also falls back to 3 where this can't see it (a
    build without the kernels still documents -param 4; GMPECM_EDW_KERNEL;
    smaller kernel sets). Results are credited with the param GMP-ECM
    reports (parse_param_used), and the t-level loop re-plans with it.
    """
    if pinned in (3, 4):
        return int(pinned)  # type: ignore[arg-type]
    if not gpu_param4_supported(ecm_path):
        return 3
    try:
        bits = int(composite).bit_length()
    except (TypeError, ValueError):
        bits = 0  # an expression GMP-ECM evaluates ("2^1277-1"): assume it fits
    return 4 if bits <= GPU_PARAM4_MAX_BITS else 3


def gpu_param_args(ecm_path: str, param: Optional[int], sigma: Optional[Union[str, int]],
                   pinned: Optional[int] = None) -> Optional[int]:
    """The -param to pass for a GPU ECM stage 1, or None to omit it.

    `param` 3 or None is the client's GPU default (configs predate -param 4).
    - A sigma decides: with a "P:" prefix it carries the param (adding a
      different -param is a GMP-ECM error), so -param is omitted; a bare
      sigma keeps the param asked for.
    - A pin (3 or 4) replaces the default.
    - On builds with -param 4 the default is left to GMP-ECM: an explicit
      -param 4 turns its fallbacks to 3 into errors.
    - Older builds get -param 3, as before.
    Any other explicit param (e.g. --param 4) is passed through.
    """
    if sigma is not None and ':' in str(sigma):
        return None
    if param not in (None, 3) or sigma is not None:
        return param if param is not None else 3
    if pinned in (3, 4):
        return pinned
    return None if gpu_param4_supported(ecm_path) else 3


def gpu_stage2_supported(ecm_path: str) -> bool:
    """
    Whether the GMP-ECM binary at ecm_path can run stage 2 on the GPU.

    GPU stage 2 builds (2026-10+) accept -resume together with -gpu (older
    builds reject that combination outright) and run stage 2 on the GPU by
    default with -gpu. They advertise -cpustage2 in their usage text, which is
    the only reliable marker: the version string did not change (still 7.0.6).

    Cached per path once the binary answers, so the probe runs once per
    process. A probe that could not run (binary briefly missing, timeout) is
    not cached: a long-running client retries it on the next call.
    """
    if ecm_path in _gpu_stage2_cache:
        return _gpu_stage2_cache[ecm_path]
    text = _usage_text(ecm_path)
    if text is None:
        return False
    supported = "-cpustage2" in text
    _gpu_stage2_cache[ecm_path] = supported
    return supported


def build_ecm_command(
    ecm_path: str,
    b1: int,
    *,
    b2: Optional[int] = None,
    k: Optional[int] = None,
    curves: Optional[int] = None,
    method: str = "ecm",
    use_gpu: bool = False,
    gpu_device: Optional[int] = None,
    gpu_curves: Optional[int] = None,
    residue_save: Optional[Path] = None,
    residue_load: Optional[Path] = None,
    verbose: bool = False,
    param: Optional[int] = None,
    sigma: Optional[Union[str, int]] = None,
    one: bool = False,
    maxmem: Optional[int] = None,
    b1done: Optional[int] = None,
) -> List[str]:
    """
    Build a GMP-ECM command line with correct flag ordering.

    Flag ordering (per GMP-ECM requirements):
        method -> GPU -> residue ops -> verbose -> param -> sigma -> -one -> curves -> B1 -> B2

    B2 rules:
        None or -1  -> omit (GMP-ECM uses its default)
        0           -> include as "0" (stage 1 only)
        >0          -> include

    Args:
        ecm_path: Path to GMP-ECM binary
        b1: B1 bound
        b2: B2 bound (None/-1 = omit, 0 = stage1 only, >0 = explicit)
        k: number of segments in stage 2; automatic if None
        curves: Number of curves (-c flag); omitted if None
        method: "ecm", "pm1", or "pp1"
        use_gpu: Enable GPU acceleration (ECM only)
        gpu_device: GPU device number (-gpudevice)
        gpu_curves: Curves per GPU batch (-gpucurves)
        residue_save: Path for -save flag
        residue_load: Path for -resume flag
        verbose: Enable -v flag. GPU ECM always gets -v regardless, because
            GMP-ECM gates its GPU stage 1 progress/ETA output behind
            OUTPUT_VERBOSE - without -v a multi-hour batch prints nothing
            at all. GMP-ECM self-throttles those lines
            ("5 early + 5 per 10s + 5 per 100s + every 1000s"), so this costs
            roughly a dozen lines per invocation however long it runs.
        param: Parametrization value (-param, ECM only)
        sigma: Sigma value (-sigma, ECM only)
        one: Stop after first factor (-one)
        maxmem: Maximum memory in MB for stage 2 (-maxmem)
        b1done: Stage 1 already complete up to this bound. When set,
            B1 is formatted as "b1done-b1" so GMP-ECM skips stage 1.
            Use b1done=b1 for pure stage 2 runs (e.g. resuming P95 residues).

    Returns:
        List of command-line arguments suitable for subprocess.
    """
    cmd: List[str] = [ecm_path]

    # 1. Method flags
    if method == "pm1":
        cmd.append("-pm1")
    elif method == "pp1":
        cmd.append("-pp1")

    # 2. GPU flags (ECM only)
    if use_gpu and method == "ecm":
        cmd.append("-gpu")
        if gpu_device is not None:
            cmd.extend(["-gpudevice", str(gpu_device)])
        if gpu_curves is not None:
            cmd.extend(["-gpucurves", str(gpu_curves)])

    # 3. Residue operations
    if residue_save:
        cmd.extend(["-save", str(residue_save)])
    if residue_load:
        cmd.extend(["-resume", str(residue_load)])

    # 4. Verbose. GPU stage 1 progress is OUTPUT_VERBOSE-gated upstream, and
    # GMP-ECM already rate-limits it, so always ask for it on GPU runs.
    if verbose or (use_gpu and method == "ecm"):
        cmd.append("-v")

    # 5. Parametrization (ECM only)
    if param is not None and method == "ecm":
        cmd.extend(["-param", str(param)])

    # 6. Sigma (ECM only)
    if sigma and method == "ecm":
        cmd.extend(["-sigma", str(sigma)])

    # 7. -one flag
    if one:
        cmd.append("-one")

    # 8. Curves
    if curves is not None:
        cmd.extend(["-c", str(curves)])

    # 9. optional k (number of segments in stage 2)
    if k is not None:
        cmd.extend(["-k", str(k)])

    # 10. optional maxmem (memory limit for stage 2 in MB)
    if maxmem is not None:
        cmd.extend(["-maxmem", str(maxmem)])

    # 11. B1 (with optional B1done prefix for stage 2 resume)
    if b1done is not None:
        cmd.append(f"{b1done}-{b1}")
    else:
        cmd.append(str(b1))

    # 12. B2: omit when None or -1
    if b2 is not None and b2 != -1:
        cmd.append(str(b2))

    return cmd
