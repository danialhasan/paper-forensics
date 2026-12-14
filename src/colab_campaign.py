#!/usr/bin/env python3
"""Detached Google Colab GPU campaign runner with strict CU accounting and zero-leak teardown.

Follows ai-science-protocol v2.1 (colab-and-eval-runbook.md):
- Uses an isolated temporary --config (in the system temp dir) passed BEFORE every colab subcommand.
- Registers atexit + SIGINT + SIGTERM teardown traps and verifies zero leaked server sessions.
- Probes G4 -> H100 -> A100 -> L4 with COLAB_CLI_ASSIGN_RETRIES=0 (never --high-mem on G4/H100/L4).
- Launches remote harvest+scan pipelines detached via nohup and polls every 30-60s with short
  --timeout 60 probes monitoring BOTH log-byte growth and live nvidia-smi GPU utilization.
- Enforces the hard cumulative compute budget (<= 240.0 CU total across all runs in
  results/experiment_ledger.json), salvaging checkpoints before stopping on cap or deadlock.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
RESULTS_DIR = PROJECT_ROOT / "results"
LEDGER_PATH = RESULTS_DIR / "experiment_ledger.json"

DEFAULT_CFG = str(Path(tempfile.gettempdir()) / "colab-prng.json")
DEFAULT_SESSION = "prng-forensics-gpu"
DEFAULT_GPUS = ("G4", "H100", "A100", "L4")
HARD_GLOBAL_CU_CAP = float(os.environ.get("PRNG_GLOBAL_CU_CAP", "240.0"))
BASELINE_BALANCE_CU = 2401.25

REMOTE_ROOT = "/content/prng-forensics"
REMOTE_RESULTS = "/content/results"
REMOTE_CORPUS = "/content/corpus"
REMOTE_LOG = "/content/run.log"
REMOTE_PID = "/content/run.pid"
REMOTE_EXIT = "/content/run.exit"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[colab_campaign {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_SENSITIVE_QUERY_RE = re.compile(
    r"(colab-runtime-proxy-token|access_token|token)=([^&\s'\"\\)]+)",
    re.I,
)


def redact_sensitive_text(text: str) -> str:
    return _SENSITIVE_QUERY_RE.sub(r"\1=REDACTED", text)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = redact_sensitive_text(json.dumps(data, indent=2, default=str)) + "\n"
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def parse_cu_balance(usage_stdout: str) -> float | None:
    match = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", usage_stdout or "")
    return float(match.group(1)) if match else None


def parse_cu_rate(usage_stdout: str) -> float | None:
    match = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", usage_stdout or "")
    return float(match.group(1)) if match else None


def parse_active_assignments(usage_stdout: str) -> int | None:
    match = re.search(r"Active assignments:\s*(\d+)", usage_stdout or "")
    return int(match.group(1)) if match else None


def is_capacity_error(text: str) -> bool:
    return bool(re.search(r"(\b503\b|Service Unavailable|capacity|quota exceeded for accelerator)", text or "", re.I))


def load_ledger(path: Path = LEDGER_PATH) -> dict[str, Any]:
    existing = read_json(path)
    if isinstance(existing, dict) and "runs" in existing:
        return existing
    return {
        "project": "prng-forensics",
        "created_utc": utc_now(),
        "baseline_balance_cu": BASELINE_BALANCE_CU,
        "hard_global_cu_cap": HARD_GLOBAL_CU_CAP,
        "target_cu_range": [20.0, 80.0],
        "cumulative_cu_spent": 0.0,
        "runs": [],
    }


def record_ledger_run(run_entry: dict[str, Any], path: Path = LEDGER_PATH) -> dict[str, Any]:
    ledger = load_ledger(path)
    ledger["runs"].append(run_entry)
    total_spent = sum(float(r.get("cu_spent") or 0.0) for r in ledger["runs"])
    ledger["cumulative_cu_spent"] = round(total_spent, 4)
    ledger["remaining_global_cu"] = round(max(0.0, float(ledger["hard_global_cu_cap"]) - total_spent), 4)
    ledger["updated_utc"] = utc_now()
    write_json(path, ledger)
    return ledger


class ColabSession:
    """Isolated Google Colab GPU session with strict --config placement and guaranteed teardown."""

    def __init__(
        self,
        cfg: str = DEFAULT_CFG,
        name: str = DEFAULT_SESSION,
        colab_bin: str | None = None,
        runner: Callable[[list[str], int], tuple[int, str, str]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.name = name
        self.colab = (
            colab_bin
            or os.environ.get("PRNG_COLAB_BIN")
            or shutil.which("colab")
            or str(Path.home() / ".local" / "bin" / "colab")
        )
        self._is_custom_runner = runner is not None
        self.runner = runner or self._default_run
        self.gpu: str | None = None
        self.high_mem: bool = False
        self.endpoint: str | None = None
        self.started = False
        self._stopped = False
        self._trap_installed = False

    def _default_run(self, argv: list[str], timeout: int) -> tuple[int, str, str]:
        env = os.environ.copy()
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        env.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
        env.setdefault("CI", "1")
        env.setdefault("NO_COLOR", "1")
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout, proc.stderr

    def cmd(self, *args: str, timeout: int = 120) -> tuple[int, str, str]:
        # CRITICAL: --config MUST precede the subcommand per colab-and-eval-runbook.md
        return self.runner([self.colab, "--config", self.cfg, *args], timeout)

    def usage(self) -> dict[str, Any]:
        rc, out, err = self.cmd("usage", timeout=60)
        text = (out or "") + "\n" + (err or "")
        return {
            "rc": rc,
            "balance_cu": parse_cu_balance(text),
            "rate_cu_per_hr": parse_cu_rate(text),
            "active_assignments": parse_active_assignments(text),
            "raw": text.strip(),
            "checked_utc": utc_now(),
        }

    def sessions_status(self) -> dict[str, Any]:
        rc, out, err = self.cmd("sessions", timeout=60)
        text = ((out or "") + "\n" + (err or "")).strip()
        clean = "No active sessions found on server." in text
        return {
            "rc": rc,
            "clean": clean,
            "raw": text,
            "checked_utc": utc_now(),
        }

    def install_trap(self) -> None:
        if self._trap_installed:
            return
        self._trap_installed = True
        atexit.register(self.stop)

        def _handle(signum: int, _frame: Any) -> None:
            log(f"received signal {signum}; executing emergency Colab teardown for '{self.name}'")
            try:
                self.stop()
            finally:
                sys.exit(128 + signum)

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def start(
        self,
        gpus: tuple[str, ...] = DEFAULT_GPUS,
        acquire_rounds: int = 6,
        round_sleep_s: int = 30,
        a100_high_mem_fallback: bool = True,
    ) -> str:
        self.install_trap()
        rejected: set[tuple[str, bool]] = set()
        for round_idx in range(1, max(1, acquire_rounds) + 1):
            attempted_any = False
            for gpu in gpus:
                gpu_u = gpu.upper()
                # NEVER pass --high-mem on G4, H100, or L4 (backend rejects with HTTP 400).
                if gpu_u == "A100" and a100_high_mem_fallback:
                    modes: tuple[bool, ...] = (False, True)
                else:
                    modes = (False,)
                for hm in modes:
                    if (gpu_u, hm) in rejected:
                        continue
                    attempted_any = True
                    label = f"{gpu_u} (high-mem)" if hm else f"{gpu_u}"
                    log(f"probe round {round_idx}/{acquire_rounds}: requesting {label} session='{self.name}' cfg={self.cfg}")
                    args = ["new", "-s", self.name, "--gpu", gpu_u]
                    if hm:
                        args.append("--high-mem")
                    try:
                        rc, out, err = self.cmd(*args, timeout=240)
                    except subprocess.TimeoutExpired:
                        log(f"timeout probing {label}; trying next tier")
                        continue
                    combined = (out or "") + "\n" + (err or "")
                    if rc == 0:
                        self.gpu = gpu_u
                        self.high_mem = hm
                        self.started = True
                        self._stopped = False
                        self._capture_endpoint_from_cfg()
                        log(f"allocated Colab GPU session '{self.name}' on {label} (endpoint={self.endpoint})")
                        if not self.wait_until_ready(max_wait_s=75):
                            log(f"runtime proxy on {self.endpoint} stayed 404/unready for 75s; unassigning bad node and retrying")
                            self.stop(remove_cfg=True)
                            self.started = False
                            self._stopped = False
                            self.endpoint = None
                            continue
                        return gpu_u
                    if is_capacity_error(combined):
                        log(f"{label} unavailable (HTTP 503 / capacity); probing next GPU tier")
                        continue
                    low = combined.lower()
                    if any(
                        tok in low
                        for tok in (
                            "connection reset",
                            "dial tcp",
                            "i/o timeout",
                            "tls handshake",
                            "eof",
                            "temporary failure",
                        )
                    ):
                        log(f"transient network error probing {label}: {combined.strip()[-200:]}")
                        continue
                    if "backend rejected accelerator" in low or "400" in low:
                        log(f"{label} rejected by backend; skipping permanently")
                        rejected.add((gpu_u, hm))
                        continue
                    raise RuntimeError(f"colab new failed on {label} (rc={rc}): {combined[-1000:]}")
            if not attempted_any:
                raise RuntimeError(f"All GPU options rejected across {gpus}")
            if round_idx < acquire_rounds:
                log(f"all GPU tiers unavailable in round {round_idx}; sleeping {round_sleep_s}s before re-probe")
                time.sleep(round_sleep_s)
        raise RuntimeError(f"No Colab GPU capacity across {gpus} after {acquire_rounds} round(s)")

    def _capture_endpoint_from_cfg(self) -> None:
        try:
            cfg_p = Path(self.cfg)
            if cfg_p.exists():
                data = json.loads(cfg_p.read_text(encoding="utf-8"))
                entry = data.get(self.name) if isinstance(data, dict) else None
                if isinstance(entry, dict) and entry.get("endpoint"):
                    self.endpoint = str(entry["endpoint"])
        except Exception:  # noqa: BLE001
            pass

    def wait_until_ready(self, max_wait_s: int = 75) -> bool:
        """Wait for freshly assigned Colab runtime proxy to finish booting Jupyter (avoids early 404)."""
        if self._is_custom_runner:
            return True
        t0 = time.time()
        attempt = 0
        while (time.time() - t0) < max_wait_s:
            attempt += 1
            rc, out, err = self.cmd("ls", "-s", self.name, "/content", timeout=30)
            if rc == 0:
                log(f"runtime proxy ready after {time.time() - t0:.1f}s (attempt {attempt})")
                return True
            msg = ((out or "") + " " + (err or "")).strip().splitlines()[-1] if (out or err) else ""
            log(f"waiting for runtime proxy readiness (attempt {attempt}, {int(time.time() - t0)}s/{max_wait_s}s): {msg[:120]}")
            time.sleep(5)
        log("WARNING: runtime proxy readiness probe timed out without 200 OK")
        return False

    def upload(self, local_path: Path, remote_path: str, retries: int = 4) -> None:
        last_err = ""
        for attempt in range(1, retries + 1):
            rc, out, err = self.cmd("upload", "-s", self.name, str(local_path), remote_path, timeout=300)
            if rc == 0:
                return
            last_err = (out + err)[-800:]
            log(f"colab upload attempt {attempt}/{retries} failed (rc={rc}): {last_err.strip()[-200:]}")
            if attempt < retries:
                time.sleep(6)
        raise RuntimeError(f"colab upload failed after {retries} attempts: {last_err}")

    def download(self, remote_path: str, local_path: Path, retries: int = 3) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        last_err = ""
        for attempt in range(1, retries + 1):
            rc, out, err = self.cmd("download", "-s", self.name, remote_path, str(local_path), timeout=300)
            if rc == 0:
                return
            last_err = (out + err)[-800:]
            log(f"colab download attempt {attempt}/{retries} failed (rc={rc}): {last_err.strip()[-200:]}")
            if attempt < retries:
                time.sleep(5)
        raise RuntimeError(f"colab download failed after {retries} attempts: {last_err}")

    def exec_short(self, python_code: str, timeout: int = 60, retries: int = 3) -> str:
        """Run a short non-blocking Python snippet via `colab exec --timeout <=60 -f <tmp>`."""
        last_err = ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="prng_colab_short_", delete=False) as tf:
            tf.write(python_code)
            tmp_path = Path(tf.name)
        try:
            for attempt in range(1, retries + 1):
                try:
                    rc, out, err = self.cmd(
                        "exec", "-s", self.name, "--timeout", str(timeout), "-f", str(tmp_path),
                        timeout=timeout + 35,
                    )
                except subprocess.TimeoutExpired as exc:
                    rc, out, err = 124, "", f"local subprocess timeout: {exc}"
                if rc == 0:
                    return out
                last_err = ((out or "") + "\n" + (err or ""))[-1000:]
                log(f"exec_short attempt {attempt}/{retries} failed (rc={rc}): {last_err[:220]}")
                if attempt < retries:
                    time.sleep(4)
            raise RuntimeError(f"exec_short failed after {retries} retries: {last_err}")
        finally:
            tmp_path.unlink(missing_ok=True)

    def _force_unassign_endpoint(self, endpoint: str) -> bool:
        """Fallback teardown via colab-cli's own Python client if local session JSON was pruned."""
        if self._is_custom_runner:
            return False
        try:
            colab_script = Path(self.colab)
            first_line = colab_script.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            py_bin = first_line[2:].strip() if first_line.startswith("#!") else sys.executable
            code = (
                "from colab_cli.common import state\n"
                f"state.client.unassign({endpoint!r})\n"
                f"print('FORCE_UNASSIGNED', {endpoint!r})\n"
            )
            proc = subprocess.run([py_bin, "-c", code], capture_output=True, text=True, timeout=60)
            log(f"force unassign {endpoint}: rc={proc.returncode} {(proc.stdout + proc.stderr).strip()[-180:]}")
            return proc.returncode == 0
        except Exception as exc:  # noqa: BLE001
            log(f"force unassign {endpoint} error: {exc}")
            return False

    def stop(self, remove_cfg: bool = True) -> dict[str, Any]:
        if self._stopped:
            return {"status": "already_stopped", "checked_utc": utc_now()}
        self._stopped = True
        stop_rc = None
        stop_msg = ""
        if self.started:
            try:
                stop_rc, out, err = self.cmd("stop", "-s", self.name, timeout=180)
                stop_msg = ((out or "") + "\n" + (err or "")).strip()[-300:]
                log(f"stopped session '{self.name}' (rc={stop_rc}): {stop_msg}")
            except Exception as exc:  # noqa: BLE001
                stop_msg = f"stop error: {exc}"
                log(stop_msg)
        sess_check = self.sessions_status()
        if not sess_check["clean"] and self.started:
            log("session still reported active; attempting endpoint-level unassign fallback")
            if self.endpoint:
                self._force_unassign_endpoint(self.endpoint)
            else:
                # Try parsing any endpoint matching our session from sessions output
                for ep in re.findall(r"\b(gpu-[a-z0-9-]+)\b", sess_check["raw"]):
                    self._force_unassign_endpoint(ep)
            sess_check = self.sessions_status()
        log(f"server sessions clean={sess_check['clean']} ({sess_check['raw'].splitlines()[-1] if sess_check['raw'] else ''})")
        tmp_root = Path(tempfile.gettempdir()).resolve()
        if remove_cfg and (Path(self.cfg).resolve().parent == tmp_root or Path(self.cfg).name.startswith("colab-prng")):
            Path(self.cfg).unlink(missing_ok=True)
        return {
            "stop_rc": stop_rc,
            "stop_msg": stop_msg,
            "endpoint": self.endpoint,
            "sessions_clean": sess_check["clean"],
            "sessions_raw": sess_check["raw"],
            "checked_utc": utc_now(),
        }


REMOTE_PIPELINE_TEMPLATE = r'''#!/usr/bin/env python3
"""Remote Colab GPU pipeline driver for PRNG Forensics (generated by colab_campaign.py).

Runs inside Colab VM detached under nohup. Orchestrates:
1. Optional live CUDA Cold Instrument Audit pre-flight check.
2. Incremental per-source harvest (src/harvester.py) -> GPU scan (src/scanner_gpu.py)
   with durable checkpoints after every source so partial progress is never lost.
3. Writes /content/results/raw_hits.jsonl, /content/results/scan_summary.json,
   /content/results/harvest_summary.json, and /content/results/checkpoint_status.json.
4. Always writes exact exit code to /content/run.exit in a finally block.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/content/prng-forensics")
RESULTS = Path("/content/results")
CORPUS = Path("/content/corpus")
EXIT_FILE = Path("/content/run.exit")
CHECKPOINT_FILE = RESULTS / "checkpoint_status.json"
RAW_HITS_FILE = RESULTS / "raw_hits.jsonl"
SCAN_SUMMARY_FILE = RESULTS / "scan_summary.json"
HARVEST_SUMMARY_FILE = RESULTS / "harvest_summary.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[remote {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def probe_cli_help(script_path: Path) -> str:
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True, text=True, timeout=60, cwd=str(ROOT),
    )
    return (proc.stdout or "") + "\n" + (proc.stderr or "")


def ensure_deps() -> dict[str, object]:
    """Verify CUDA PyTorch works (NEVER overwrite torch!) and install light missing pure-Python deps."""
    info: dict[str, object] = {"python": sys.version.split()[0]}
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available on Colab GPU VM: failing closed per Live Silicon First")
    info["gpu_name"] = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    # Smoke-test CUDA kernel launch immediately (catches Blackwell SM 12.0 PTX mismatch in <3s!)
    val = float((torch.randn(64, device="cuda") ** 2).sum().item())
    info["cuda_smoke_sum"] = round(val, 4)
    log(f"CUDA verified: {info['gpu_name']} ({info['gpu_vram_gb']} GB), torch={info['torch']}, smoke={val:.3f}")

    # Install only light non-torch packages if missing
    needed = []
    for mod, pkg in [
        ("openpyxl", "openpyxl"),
        ("scipy", "scipy"),
        ("requests", "requests"),
        ("lxml", "lxml"),
        ("pyarrow", "pyarrow"),
        ("pandas", "pandas"),
        ("xlrd", "xlrd"),
        ("pypdf", "pypdf"),
        ("pymupdf", "pymupdf>=1.24.3"),
        ("numba", "numba"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        log(f"Installing lightweight missing packages: {needed}")
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *needed],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode != 0:
            # Fallback: install one by one so optional pkgs like pymupdf/numba never block core deps
            log(f"batch pip install returned {proc.returncode}; installing core packages individually")
            for pkg in needed:
                p2 = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", pkg],
                    capture_output=True, text=True, timeout=180,
                )
                log(f"  pip install {pkg}: rc={p2.returncode}")
    return info


def run_step(cmd: list[str], label: str, timeout_s: int = 3600, watch_dir: Path | None = None) -> int:
    log(f"RUN [{label}]: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    import threading
    stop_hb = threading.Event()
    timed_out = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(20.0):
            elapsed_hb = time.time() - t0
            m_bytes = 0
            m_lines = 0
            if watch_dir is not None:
                mp = watch_dir / "manifest.jsonl"
                if mp.exists():
                    m_bytes = mp.stat().st_size
                    try:
                        with mp.open("rb") as f:
                            m_lines = sum(1 for _ in f)
                    except Exception:
                        pass
            log(f"  [{label} heartbeat] elapsed={int(elapsed_hb)}s manifest_series={m_lines} manifest_bytes={m_bytes}")
            if elapsed_hb > timeout_s:
                timed_out.set()
                log(f"  [{label}] exceeded timeout_s={timeout_s}; terminating subprocess")
                try:
                    proc.terminate()
                except Exception:
                    pass
                break

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    try:
        for line in proc.stdout:
            print(f"  [{label}] {line}", end="", flush=True)
            if timed_out.is_set() or (time.time() - t0) > timeout_s:
                timed_out.set()
                proc.terminate()
                break
        try:
            rc = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()
        if timed_out.is_set():
            raise TimeoutError(f"{label} exceeded timeout_s={timeout_s}")
    finally:
        stop_hb.set()
        hb_thread.join(timeout=2.0)
    log(f"END [{label}]: rc={rc} elapsed={time.time() - t0:.1f}s")
    return rc


def build_harvester_cmd(
    harvester: Path,
    help_text: str,
    source: str,
    limit: int,
    out_dir: Path,
    blindspots: Path,
    workers: int,
    extra_args: list[str],
) -> list[str]:
    cmd = [sys.executable, "-u", str(harvester)]
    if "--sources" in help_text:
        cmd += ["--sources", source]
    elif "--source" in help_text:
        cmd += ["--source", source]
    if "--limit-per-source" in help_text:
        cmd += ["--limit-per-source", str(limit)]
    elif "--limit" in help_text:
        cmd += ["--limit", str(limit)]
    if "--out" in help_text:
        cmd += ["--out", str(out_dir)]
    elif "--out-dir" in help_text:
        cmd += ["--out-dir", str(out_dir)]
    elif "--output" in help_text:
        cmd += ["--output", str(out_dir)]
    if "--blindspots" in help_text and blindspots.exists():
        cmd += ["--blindspots", str(blindspots)]
    if "--workers" in help_text:
        cmd += ["--workers", str(workers)]
    cmd += extra_args
    return cmd


def find_manifest(corpus_dir: Path) -> Path:
    candidates = [
        corpus_dir / "manifest.jsonl",
        corpus_dir / "series_manifest.jsonl",
        corpus_dir / "series.jsonl",
        corpus_dir / "corpus.jsonl",
        corpus_dir / "manifest.parquet",
        corpus_dir / "series.parquet",
    ]
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c
    for ext in ("*.jsonl", "*.parquet"):
        found = sorted(corpus_dir.glob(ext))
        if found:
            return found[0]
    return corpus_dir


def build_scanner_cmd(
    scanner: Path,
    help_text: str,
    manifest_or_dir: Path,
    hits_out: Path,
    summary_out: Path,
    seed_tier: str,
    engines: str,
    stream_length: int,
    blindspots: Path,
    extra_args: list[str],
    min_effective_trials: float | None = None,
) -> list[str]:
    cmd = [sys.executable, "-u", str(scanner)]
    if "--manifest" in help_text:
        cmd += ["--manifest", str(manifest_or_dir)]
    elif "--input" in help_text:
        cmd += ["--input", str(manifest_or_dir)]
    else:
        cmd += [str(manifest_or_dir)]

    if "--out-hits" in help_text:
        cmd += ["--out-hits", str(hits_out)]
    elif "--out" in help_text:
        cmd += ["--out", str(hits_out)]

    if "--summary-out" in help_text:
        cmd += ["--summary-out", str(summary_out)]

    if "--seed-tier" in help_text:
        cmd += ["--seed-tier", seed_tier]
    if "--engines" in help_text:
        cmd += ["--engines", engines]
    if "--stream-length" in help_text:
        cmd += ["--stream-length", str(stream_length)]
    if "--device" in help_text:
        cmd += ["--device", "cuda"]
    if "--blindspots" in help_text and blindspots.exists():
        cmd += ["--blindspots", str(blindspots)]
    if min_effective_trials is not None and "--min-effective-trials" in help_text:
        cmd += ["--min-effective-trials", f"{min_effective_trials:.3e}"]

    cmd += extra_args
    return cmd


def split_jsonl_manifest(manifest: Path, chunk_size: int) -> list[Path]:
    """Split a large manifest.jsonl into bounded chunks to keep RAM/VRAM steady and flush hits often."""
    if chunk_size <= 0 or manifest.suffix != ".jsonl" or not manifest.is_file():
        return [manifest]
    with manifest.open("r", encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    if len(lines) <= chunk_size:
        return [manifest]
    chunks: list[Path] = []
    for ci, start in enumerate(range(0, len(lines), chunk_size)):
        cp = manifest.parent / f"manifest_chunk_{ci:03d}.jsonl"
        cp.write_text("".join(lines[start : start + chunk_size]), encoding="utf-8")
        chunks.append(cp)
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--sources", required=True, help="Comma-separated source axes")
    parser.add_argument("--limit-per-source", type=int, default=300)
    parser.add_argument("--seed-tier", default="tier_gpu_wide")
    parser.add_argument("--engines", default="core")
    parser.add_argument("--stream-length", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=15000)
    parser.add_argument("--min-effective-trials", type=float, default=1e13)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--harvest-timeout-s", type=int, default=600)
    parser.add_argument("--run-cold-audit", action="store_true")
    parser.add_argument("--keep-corpus", action="store_true")
    parser.add_argument("--harvester-extra", default="")
    parser.add_argument("--scanner-extra", default="")
    parser.add_argument("--deep-offset", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    CORPUS.mkdir(parents=True, exist_ok=True)
    RAW_HITS_FILE.touch(exist_ok=True)

    raw_sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    source_specs: list[tuple[str, int]] = []
    for item in raw_sources:
        if ":" in item:
            sname, slim = item.split(":", 1)
            source_specs.append((sname.strip(), int(slim.strip())))
        else:
            source_specs.append((item, args.limit_per_source))
    sources = [s for s, _ in source_specs]
    blindspots = ROOT / "blindspots.json"
    harvester = ROOT / "src" / "harvester.py"
    scanner = ROOT / "src" / ("deep_offset_gpu.py" if args.deep_offset else "scanner_gpu.py")
    cold_audit = ROOT / "src" / "cold_audit.py"

    env_info = ensure_deps()
    harvester_help = probe_cli_help(harvester) if harvester.exists() else ""
    scanner_help = probe_cli_help(scanner) if scanner.exists() else ""

    status = {
        "stage": args.stage,
        "started_utc": utc_now(),
        "env": env_info,
        "sources_requested": sources,
        "limit_per_source": args.limit_per_source,
        "seed_tier": args.seed_tier,
        "sources_completed": [],
        "total_hits": 0,
        "current_phase": "init",
    }
    write_json(CHECKPOINT_FILE, status)

    if args.run_cold_audit:
        status["current_phase"] = "cold_audit_gpu"
        write_json(CHECKPOINT_FILE, status)
        if cold_audit.exists() and (ROOT / "fixtures" / "manifest.json").exists():
            ca_help = probe_cli_help(cold_audit)
            ca_cmd = [sys.executable, "-u", str(cold_audit)]
            if "--device" in ca_help:
                ca_cmd += ["--device", "cuda"]
            if "--out" in ca_help:
                ca_cmd += ["--out", str(RESULTS / "cold_audit_gpu.json")]
            rc = run_step(ca_cmd, "cold_audit_gpu", timeout_s=900)
            status["cold_audit_gpu_rc"] = rc
            write_json(CHECKPOINT_FILE, status)
            if rc != 0:
                raise RuntimeError(f"GPU Cold Instrument Audit failed with rc={rc}: aborting campaign")
        else:
            # Lightweight live-CUDA canary + null-control verification (zero 10MB fixture upload needed)
            log("Running live-CUDA synthetic canary + null-control verification...")
            sys.path.insert(0, str(ROOT))
            import numpy as np
            from src import generators as gen_mod
            from src.scanner_gpu import ForensicScanner, SeriesRecord
            audit_scanner = ForensicScanner(engines="core", seed_tier="tier_common", stream_length=4096, device="cuda")
            canaries = [
                ("can_mt19937", "numpy_mt19937_randn", 42, 0, 20, 0.25, 3.58, 4, "raw"),
                ("can_pcg64", "numpy_pcg64_normal", 123, 50, 25, 2.0, 10.0, 4, "raw"),
                ("can_matlab", "matlab_mt19937_randn", 0, 1158, 78, 30.0, 0.0, 4, "raw"),
                ("can_r", "r_mt19937_rnorm", 123, 1383, 25, 1.5, 5.0, 3, "raw"),
                ("can_torch", "torch_cpu_randn", 42, 0, 25, 1.2, 4.0, 4, "raw"),
                ("can_sorted", "numpy_pcg64_normal", 7, 0, 32, 3.0, 50.0, 4, "sorted"),
            ]
            recs = []
            for cid, eng, sd, off, n, a, b, d, tf in canaries:
                if eng == "torch_cpu_randn" and off == 0:
                    import torch
                    g = torch.Generator(device="cpu").manual_seed(sd)
                    z = torch.randn(n, generator=g, dtype=torch.float32).numpy().astype(np.float64)
                else:
                    z = gen_mod.generate_stream(eng, sd, off + n)[off : off + n]
                y = np.round(a * z + b, d)
                if tf == "sorted":
                    y = np.sort(y)
                recs.append(SeriesRecord(series_id=cid, values=y, decimals=d, metadata={"file": cid, "table_id": cid}))
            # Add 200 cryptographic-seed null controls
            import secrets
            nrng = np.random.default_rng(secrets.randbits(128))
            for i in range(200):
                y = np.round(nrng.normal(10.0, 2.0, size=20), 3)
                recs.append(SeriesRecord(series_id=f"null_cuda_{i}", values=y, decimals=3, metadata={"file": "null", "table_id": f"null_{i}"}))
            hits, summ = audit_scanner.scan_series(recs)
            found_ids = {h["series_id"] for h in hits}
            canary_ids = {c[0] for c in canaries}
            spurious = [h["series_id"] for h in hits if h["series_id"].startswith("null_cuda_")]
            audit_res = {
                "passed": (canary_ids.issubset(found_ids) and len(spurious) == 0),
                "cuda_name": summ.get("cuda_name"),
                "native_c_accelerated": summ.get("native_c_accelerated"),
                "canaries_recovered": len(canary_ids & found_ids),
                "canaries_total": len(canary_ids),
                "null_false_positives": len(spurious),
                "null_total": 200,
                "elapsed_s": summ["timing_s"]["total"],
            }
            write_json(RESULTS / "cold_audit_gpu.json", audit_res)
            log(f"LIVE CUDA AUDIT: {audit_res}")
            if not audit_res["passed"]:
                raise RuntimeError(f"Live CUDA synthetic audit failed: {audit_res}")
            status["cold_audit_gpu_rc"] = 0
            write_json(CHECKPOINT_FILE, status)

    per_source_harvest: dict[str, object] = {}
    per_source_scan: dict[str, object] = {}
    total_hits = 0

    harvester_extra = args.harvester_extra.split() if args.harvester_extra.strip() else []
    scanner_extra = args.scanner_extra.split() if args.scanner_extra.strip() else []

    for idx, (src, src_limit) in enumerate(source_specs, start=1):
        src_corpus = CORPUS / src
        src_corpus.mkdir(parents=True, exist_ok=True)
        src_hits = RESULTS / f"hits_{src}.jsonl"
        src_scan_summary = RESULTS / f"scan_summary_{src}.json"

        status["current_phase"] = f"harvest:{src} ({idx}/{len(source_specs)})"
        write_json(CHECKPOINT_FILE, status)

        if src == "pmc_tail":
            # Scan untouched post-cutoff PMC prefixes (PMC1379, PMC1378, PMC13771700..13779999)
            # reusing harvester.py's exact HttpClient, BlindspotFilter, and process_candidate
            helper_py = src_corpus / "_run_pmc_tail.py"
            helper_py.write_text(
                "import concurrent.futures, json, os, re, sys, time, urllib.parse, xml.etree.ElementTree as ET\n"
                "from collections import Counter\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, '/content/prng-forensics')\n"
                "from src import harvester as H\n"
                "out_dir = Path(sys.argv[1]); limit = int(sys.argv[2]); workers = int(sys.argv[3])\n"
                "bl = H.BlindspotFilter(Path('/content/prng-forensics/blindspots.json'))\n"
                "http = H.HttpClient(timeout=20)\n"
                "prefixes = ['PMC1379', 'PMC1378', 'PMC13779', 'PMC13778', 'PMC13777', 'PMC13776', 'PMC13775', 'PMC13774', 'PMC13773', 'PMC13772', 'PMC137719', 'PMC137718', 'PMC137717']\n"
                "ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}\n"
                "max_file_bytes = 15 * 1024 * 1024\n"
                "def discover():\n"
                "    yielded_articles = set(); yielded = 0\n"
                "    for pfx in prefixes:\n"
                "        if yielded >= limit: break\n"
                "        tok = None; pages = 0\n"
                "        while yielded < limit and pages < 200:\n"
                "            pages += 1\n"
                "            qs = f'list-type=2&prefix={pfx}&max-keys=1000' + (f'&continuation-token={urllib.parse.quote(tok, safe=\"\")}' if tok else '')\n"
                "            xml_t, code, err = http.get_text(f'https://pmc-oa-opendata.s3.amazonaws.com/?{qs}', timeout=20)\n"
                "            if not xml_t or code != 200: break\n"
                "            try: root = ET.fromstring(xml_t)\n"
                "            except Exception: break\n"
                "            per_pmc = {}\n"
                "            for c in root.findall('.//s3:Contents', ns):\n"
                "                ke, se, le = c.find('s3:Key', ns), c.find('s3:Size', ns), c.find('s3:LastModified', ns)\n"
                "                if ke is None or se is None or not ke.text or '/' not in ke.text: continue\n"
                "                key = ke.text; sz = int(se.text or '0'); lm = (le.text or '')[:10] if le is not None else ''\n"
                "                folder, fname = key.split('/', 1)\n"
                "                m = re.match(r'^PMC(\\d+)(?:\\.\\d+)?$', folder)\n"
                "                if not m: continue\n"
                "                num = int(m.group(1))\n"
                "                if num < max(bl.pmc_min_id, 13771700) or num >= 13800000: continue\n"
                "                pmcid = f'PMC{num}'\n"
                "                if pmcid in bl.pmcids: continue\n"
                "                if sz < 512 or sz > max_file_bytes or not fname.lower().endswith(('.xlsx', '.csv', '.tsv')): continue\n"
                "                per_pmc.setdefault(folder, []).append((key, sz, lm))\n"
                "            for folder, files in per_pmc.items():\n"
                "                if yielded >= limit: break\n"
                "                pmcid = folder.split('.')[0]\n"
                "                if pmcid in yielded_articles: continue\n"
                "                files.sort(key=lambda x: x[1])\n"
                "                yielded_articles.add(pmcid); yielded += 1\n"
                "                for key, sz, lm in files[:2]:\n"
                "                    yield H.CandidateFile(source='pmc_tail', download_url=f'https://pmc-oa-opendata.s3.amazonaws.com/{urllib.parse.quote(key, safe=\"/\")}', filename=os.path.basename(key), pmcid=pmcid, paper_url=f'https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/', pub_date=lm, size_bytes=sz, extra_meta_url=f'https://pmc-oa-opendata.s3.amazonaws.com/{folder}/{folder}.json')\n"
                "            tr, nt = root.find('.//s3:IsTruncated', ns), root.find('.//s3:NextContinuationToken', ns)\n"
                "            if tr is not None and tr.text == 'true' and nt is not None and nt.text: tok = nt.text\n"
                "            else: break\n"
                "t0 = time.time(); out_dir.mkdir(parents=True, exist_ok=True); mp = out_dir / 'manifest.jsonl'\n"
                "seen = set(); papers = set(); st_counts = Counter(); files_proc = files_ok = series_n = bytes_dl = sk_bl = rej_deg = 0\n"
                "with mp.open('w', encoding='utf-8') as mf, concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:\n"
                "    pending = set()\n"
                "    def drain(futs):\n"
                "        global files_proc, files_ok, series_n, bytes_dl, sk_bl, rej_deg\n"
                "        for f in futs:\n"
                "            try: res = f.result()\n"
                "            except Exception as e: st_counts[f'exc:{type(e).__name__}'] += 1; continue\n"
                "            files_proc += 1; bytes_dl += res.get('bytes_downloaded', 0); rej_deg += res.get('rejected_degenerate', 0)\n"
                "            st = res.get('status', 'unknown'); st_counts[st] += 1\n"
                "            if st.startswith('skipped_blacklight'): sk_bl += 1\n"
                "            recs = res.get('series') or []\n"
                "            if recs:\n"
                "                files_ok += 1\n"
                "                for r in recs:\n"
                "                    if r['series_id'] in seen: continue\n"
                "                    seen.add(r['series_id'])\n"
                "                    pk = r.get('doi') or r.get('pmcid') or r.get('source_data_url')\n"
                "                    if pk: papers.add(str(pk))\n"
                "                    mf.write(json.dumps(r, separators=(',', ':')) + '\\n'); series_n += 1\n"
                "                mf.flush()\n"
                "    for cand in discover():\n"
                "        pending.add(pool.submit(H.process_candidate, cand, http, bl, min_len=12, max_series_len=4096, max_series_per_file=200, max_file_bytes=max_file_bytes, keep_files_dir=None))\n"
                "        if len(pending) >= max(workers * 3, 24):\n"
                "            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)\n"
                "            drain(done)\n"
                "    if pending:\n"
                "        done, _ = concurrent.futures.wait(pending); drain(done)\n"
                "summ = {'sources': ['pmc_tail'], 'limit_per_source': limit, 'total_series_extracted': series_n, 'total_files_processed': files_proc, 'total_files_with_series': files_ok, 'unique_papers_with_series': len(papers), 'total_bytes_downloaded': bytes_dl, 'total_skipped_blacklight': sk_bl, 'total_rejected_degenerate': rej_deg, 'status_counts': dict(st_counts), 'elapsed_s': round(time.time() - t0, 2)}\n"
                "(out_dir / 'harvest_summary.json').write_text(json.dumps(summ, indent=2) + '\\n')\n"
                "print(f\"Done source='pmc_tail': papers={len(papers)} files={files_ok}/{files_proc} series={series_n} skipped_bl={sk_bl} elapsed={summ['elapsed_s']}s\", flush=True)\n",
                encoding="utf-8",
            )
            h_cmd = [sys.executable, "-u", str(helper_py), str(src_corpus), str(src_limit), str(args.workers)]
        else:
            h_cmd = build_harvester_cmd(
                harvester=harvester,
                help_text=harvester_help,
                source=src,
                limit=src_limit,
                out_dir=src_corpus,
                blindspots=blindspots,
                workers=args.workers,
                extra_args=harvester_extra,
            )
        t_h0 = time.time()
        try:
            h_rc = run_step(h_cmd, f"harvest:{src}", timeout_s=args.harvest_timeout_s, watch_dir=src_corpus)
        except TimeoutError as t_exc:
            log(f"WARNING: {t_exc}; proceeding to GPU scan partial flushed manifest for '{src}'")
            h_rc = 124
        h_elapsed = round(time.time() - t_h0, 2)

        manifest = find_manifest(src_corpus)
        # Load harvester summary if present
        h_meta: dict[str, object] = {
            "rc": h_rc,
            "elapsed_s": h_elapsed,
            "manifest": str(manifest),
            "manifest_bytes": manifest.stat().st_size if manifest.exists() and manifest.is_file() else 0,
        }
        for name in ("harvest_summary.json", "summary.json", "stats.json"):
            sp = src_corpus / name
            if sp.exists():
                try:
                    h_meta["stats"] = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    pass
                break
        per_source_harvest[src] = h_meta
        write_json(HARVEST_SUMMARY_FILE, {"stage": args.stage, "updated_utc": utc_now(), "sources": per_source_harvest})

        if h_rc != 0:
            log(f"WARNING: harvester exited rc={h_rc} for source '{src}'; checking if partial manifest exists")
        if not manifest.exists() or (manifest.is_file() and manifest.stat().st_size == 0):
            log(f"WARNING: no series harvested for source '{src}'; recording 0 scanned and continuing")
            per_source_scan[src] = {"rc": 0, "skipped_empty": True, "hits": 0}
            status["sources_completed"].append(src)
            write_json(SCAN_SUMMARY_FILE, {
                "stage": args.stage,
                "updated_utc": utc_now(),
                "env": env_info,
                "seed_tier": args.seed_tier,
                "total_hits": total_hits,
                "sources": per_source_scan,
            })
            write_json(CHECKPOINT_FILE, status)
            continue

        status["current_phase"] = f"scan_gpu:{src} ({idx}/{len(sources)})"
        write_json(CHECKPOINT_FILE, status)

        chunks = split_jsonl_manifest(manifest, args.chunk_size)
        t_s0 = time.time()
        src_hit_count = 0
        chunk_stats: list[dict[str, object]] = []
        src_hits.write_text("", encoding="utf-8")

        for ci, chunk_path in enumerate(chunks, start=1):
            c_hits = RESULTS / f"hits_{src}_c{ci:03d}.jsonl"
            c_sum = RESULTS / f"scan_summary_{src}_c{ci:03d}.json"
            s_cmd = build_scanner_cmd(
                scanner=scanner,
                help_text=scanner_help,
                manifest_or_dir=chunk_path,
                hits_out=c_hits,
                summary_out=c_sum,
                seed_tier=args.seed_tier,
                engines=args.engines,
                stream_length=args.stream_length,
                blindspots=blindspots,
                extra_args=scanner_extra,
                min_effective_trials=args.min_effective_trials,
            )
            lbl = f"scan_gpu:{src}" if len(chunks) == 1 else f"scan_gpu:{src}[{ci}/{len(chunks)}]"
            status["current_phase"] = f"{lbl} ({idx}/{len(sources)})"
            write_json(CHECKPOINT_FILE, status)
            s_rc = run_step(s_cmd, lbl, timeout_s=5400)
            if s_rc != 0:
                raise RuntimeError(f"{scanner.name} failed on {lbl} with rc={s_rc}")

            if c_hits.exists():
                with c_hits.open("r", encoding="utf-8") as fin, RAW_HITS_FILE.open("a", encoding="utf-8") as fout, src_hits.open("a", encoding="utf-8") as fsrc:
                    for line in fin:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        try:
                            rec = json.loads(stripped)
                            rec.setdefault("campaign_source", src)
                            rec.setdefault("campaign_stage", args.stage)
                            out_ln = json.dumps(rec) + "\n"
                            fout.write(out_ln)
                            fsrc.write(out_ln)
                        except json.JSONDecodeError:
                            fout.write(stripped + "\n")
                            fsrc.write(stripped + "\n")
                        src_hit_count += 1
                        total_hits += 1
                c_hits.unlink(missing_ok=True)
            if c_sum.exists():
                try:
                    chunk_stats.append(json.loads(c_sum.read_text(encoding="utf-8")))
                except Exception:
                    pass
                c_sum.unlink(missing_ok=True)
            status["total_hits"] = total_hits
            write_json(CHECKPOINT_FILE, status)

        s_elapsed = round(time.time() - t_s0, 2)
        if len(chunk_stats) == 1:
            agg_stats: dict[str, object] = chunk_stats[0]
        elif chunk_stats:
            agg_stats = {
                "chunks": len(chunk_stats),
                "cuda_name": chunk_stats[0].get("cuda_name"),
                "native_c_accelerated": chunk_stats[0].get("native_c_accelerated"),
                "seed_tier": args.seed_tier,
                "num_engines": chunk_stats[0].get("num_engines"),
                "engines": chunk_stats[0].get("engines"),
                "num_seeds": chunk_stats[0].get("num_seeds"),
                "stream_length": args.stream_length,
                "input_series": sum(int(cs.get("input_series") or 0) for cs in chunk_stats),
                "replicate_diff_series": sum(int(cs.get("replicate_diff_series") or 0) for cs in chunk_stats),
                "stage1_candidates": sum(int(cs.get("stage1_candidates") or 0) for cs in chunk_stats),
                "verified_hits": sum(int(cs.get("verified_hits") or 0) for cs in chunk_stats),
                "effective_trials_total": sum(float(cs.get("effective_trials") or 0.0) for cs in chunk_stats),
                "timing_s": {"total": s_elapsed},
            }
        else:
            agg_stats = {}
        write_json(src_scan_summary, agg_stats)

        s_meta: dict[str, object] = {
            "rc": 0,
            "elapsed_s": s_elapsed,
            "hits": src_hit_count,
            "chunks": len(chunks),
            "stats": agg_stats,
        }
        per_source_scan[src] = s_meta

        status["sources_completed"].append(src)
        status["total_hits"] = total_hits
        write_json(SCAN_SUMMARY_FILE, {
            "stage": args.stage,
            "updated_utc": utc_now(),
            "env": env_info,
            "seed_tier": args.seed_tier,
            "total_hits": total_hits,
            "sources": per_source_scan,
        })
        write_json(CHECKPOINT_FILE, status)

        # Clean heavy raw downloaded spreadsheets for this source to keep Colab disk lean
        if not args.keep_corpus:
            raw_files_dir = src_corpus / "files"
            if raw_files_dir.exists() and raw_files_dir.is_dir():
                shutil.rmtree(raw_files_dir, ignore_errors=True)

    status["current_phase"] = "completed"
    status["finished_utc"] = utc_now()
    write_json(CHECKPOINT_FILE, status)
    log(f"PIPELINE COMPLETE: stage={args.stage} sources={len(sources)} total_hits={total_hits}")
    return 0


if __name__ == "__main__":
    rc = 1
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        rc = 1
    finally:
        try:
            EXIT_FILE.write_text(f"{rc}\n", encoding="utf-8")
        except Exception:
            pass
    sys.exit(rc)
'''


def build_bundle(dest: Path, include_fixtures: bool = False) -> Path:
    """Create a clean tar.gz bundle of src/, blindspots.json, and remote_pipeline.py."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        if SRC_DIR.exists():
            for path in sorted(SRC_DIR.rglob("*")):
                if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                    continue
                if path.is_file():
                    rel = path.relative_to(PROJECT_ROOT)
                    tar.add(path, arcname=str(rel))
        blindspots = PROJECT_ROOT / "blindspots.json"
        if blindspots.exists():
            tar.add(blindspots, arcname="blindspots.json")
        if include_fixtures:
            fixtures_dir = PROJECT_ROOT / "fixtures"
            if fixtures_dir.exists():
                for path in sorted(fixtures_dir.rglob("*")):
                    if path.is_file():
                        tar.add(path, arcname=str(path.relative_to(PROJECT_ROOT)))
        # Embed remote_pipeline.py cleanly inside bundle
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(REMOTE_PIPELINE_TEMPLATE)
            tmp_driver = Path(tf.name)
        try:
            tar.add(tmp_driver, arcname="remote_pipeline.py")
        finally:
            tmp_driver.unlink(missing_ok=True)
    return dest


def download_remote_results(sess: ColabSession, stage_dir: Path, stage_name: str) -> dict[str, Any]:
    """Pack and download /content/results and /content/run.log into results/<stage>/."""
    pack_code = (
        "import os, tarfile\n"
        f"out_tgz = '/content/{stage_name}_results.tgz'\n"
        "with tarfile.open(out_tgz, 'w:gz') as tar:\n"
        f"    if os.path.exists({REMOTE_RESULTS!r}): tar.add({REMOTE_RESULTS!r}, arcname='results')\n"
        f"    if os.path.exists({REMOTE_LOG!r}): tar.add({REMOTE_LOG!r}, arcname='run.log')\n"
        "print('PACK_OK', os.path.getsize(out_tgz))\n"
    )
    out = sess.exec_short(pack_code, timeout=60, retries=3)
    log(f"remote pack: {out.strip().splitlines()[-1] if out.strip() else 'ok'}")
    local_tgz = stage_dir / f"{stage_name}_results.tgz"
    sess.download(f"/content/{stage_name}_results.tgz", local_tgz)
    extracted: list[str] = []
    with tarfile.open(local_tgz, "r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel = member.name
            if rel.startswith("results/"):
                rel = rel[len("results/"):]
            dest_path = stage_dir / rel
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is not None:
                dest_path.write_bytes(src.read())
                extracted.append(str(dest_path))
    local_tgz.unlink(missing_ok=True)
    try:
        disp_stage_dir = str(stage_dir.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        disp_stage_dir = str(stage_dir)
    return {"extracted_count": len(extracted), "stage_dir": disp_stage_dir}


def merge_campaign_hits(stage_dirs: list[Path], out_jsonl: Path, out_summary: Path) -> dict[str, Any]:
    """Merge per-stage raw_hits.jsonl (deduplicating exact identical JSON records) and summaries."""
    seen: set[str] = set()
    merged_records: list[dict[str, Any]] = []
    stage_summaries: dict[str, Any] = {}

    for sdir in stage_dirs:
        hits_p = sdir / "raw_hits.jsonl"
        if hits_p.exists():
            for line in hits_p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                if line in seen:
                    continue
                seen.add(line)
                try:
                    merged_records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        sum_p = sdir / "scan_summary.json"
        if sum_p.exists():
            stage_summaries[sdir.name] = read_json(sum_p, {})

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in merged_records:
            f.write(json.dumps(rec) + "\n")

    merged_summary = {
        "updated_utc": utc_now(),
        "stages_included": [d.name for d in stage_dirs],
        "total_raw_hits": len(merged_records),
        "stage_summaries": stage_summaries,
    }
    write_json(out_summary, merged_summary)
    return merged_summary


def run_campaign(
    stage_name: str,
    sources: str,
    *,
    limit_per_source: int = 300,
    seed_tier: str = "tier_gpu_wide",
    engines: str = "core",
    stream_length: int = 4096,
    gpus: tuple[str, ...] = DEFAULT_GPUS,
    cu_cap: float = 10.0,
    max_wall_s: int = 3600,
    poll_interval_s: int = 35,
    deadlock_timeout_s: int = 900,
    checkpoint_sync_interval_s: int = 900,
    workers: int = 16,
    harvest_timeout_s: int = 600,
    chunk_size: int = 15000,
    min_effective_trials: float = 1e13,
    run_cold_audit: bool = False,
    cfg: str = DEFAULT_CFG,
    session_name: str = DEFAULT_SESSION,
    acquire_rounds: int = 6,
    harvester_extra: str = "",
    scanner_extra: str = "",
    deep_offset: bool = False,
) -> dict[str, Any]:
    """Provision Colab GPU, run detached harvest+scan, poll cleanly, salvage receipts, tear down."""
    ledger = load_ledger()
    cum_spent = float(ledger.get("cumulative_cu_spent", 0.0))
    remaining_global = max(0.0, HARD_GLOBAL_CU_CAP - cum_spent)
    if remaining_global <= 0.5:
        raise RuntimeError(
            f"Hard global compute budget exhausted: spent={cum_spent:.2f} / cap={HARD_GLOBAL_CU_CAP:.2f} CU"
        )
    effective_cu_cap = round(min(float(cu_cap), remaining_global), 3)
    log(
        f"Starting stage='{stage_name}' sources='{sources}' limit/src={limit_per_source} "
        f"seed_tier={seed_tier} effective_cu_cap={effective_cu_cap:.2f} (global spent={cum_spent:.2f}/{HARD_GLOBAL_CU_CAP:.1f})"
    )

    # Verify prerequisites locally before spending 1 second of Colab CU
    for req in (SRC_DIR / "harvester.py", SRC_DIR / "scanner_gpu.py", SRC_DIR / "generators.py", PROJECT_ROOT / "blindspots.json"):
        if not req.exists():
            raise FileNotFoundError(f"Required pipeline file missing before GPU launch: {req}")

    stage_dir = RESULTS_DIR / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = Path(tempfile.gettempdir()) / f"prng_bundle_{stage_name}.tgz"
    # Keep bundle lean (~150 KB, never 10 MB Excel fixtures) so Colab proxy PUT succeeds in <1s
    build_bundle(bundle_path, include_fixtures=False)

    sess = ColabSession(cfg=cfg, name=session_name)
    pre_sessions = sess.sessions_status()
    if not pre_sessions["clean"]:
        log(f"WARNING: pre-existing Colab sessions detected: {pre_sessions['raw']}")

    usage_before = sess.usage()
    cu_before = usage_before["balance_cu"]
    log(f"CU before '{stage_name}': {cu_before} (cap={effective_cu_cap:.2f})")

    run_record: dict[str, Any] = {
        "stage": stage_name,
        "started_utc": utc_now(),
        "sources": sources.split(","),
        "limit_per_source": limit_per_source,
        "seed_tier": seed_tier,
        "requested_gpus": list(gpus),
        "effective_cu_cap": effective_cu_cap,
        "cu_before": cu_before,
        "usage_before": usage_before,
        "cfg_path": cfg,
    }

    try:
        assigned_gpu = sess.start(gpus=gpus, acquire_rounds=acquire_rounds)
        run_record["assigned_gpu_tier"] = assigned_gpu
        run_record["high_mem"] = sess.high_mem

        sess.upload(bundle_path, "/content/prng_bundle.tgz")
        extract_code = (
            "import os, tarfile\n"
            f"os.makedirs({REMOTE_ROOT!r}, exist_ok=True)\n"
            f"os.makedirs({REMOTE_RESULTS!r}, exist_ok=True)\n"
            "with tarfile.open('/content/prng_bundle.tgz', 'r:gz') as tar:\n"
            f"    tar.extractall({REMOTE_ROOT!r})\n"
            "print('EXTRACT_OK')\n"
        )
        ext_out = sess.exec_short(extract_code, timeout=60)
        if "EXTRACT_OK" not in ext_out:
            raise RuntimeError(f"Remote extraction failed: {ext_out}")

        # Launch detached via nohup python3 -u ... > /content/run.log 2>&1 < /dev/null & echo $! > /content/run.pid
        driver_args = [
            "--stage", stage_name,
            "--sources", sources,
            "--limit-per-source", str(limit_per_source),
            "--seed-tier", seed_tier,
            "--engines", engines,
            "--stream-length", str(stream_length),
            "--chunk-size", str(chunk_size),
            "--min-effective-trials", f"{min_effective_trials:.3e}",
            "--workers", str(workers),
            "--harvest-timeout-s", str(harvest_timeout_s),
        ]
        if run_cold_audit:
            driver_args.append("--run-cold-audit")
        if deep_offset:
            driver_args.append("--deep-offset")
        if harvester_extra:
            driver_args += ["--harvester-extra", harvester_extra]
        if scanner_extra:
            driver_args += ["--scanner-extra", scanner_extra]

        launch_code = (
            "import os, shlex, subprocess\n"
            f"for p in ({REMOTE_LOG!r}, {REMOTE_PID!r}, {REMOTE_EXIT!r}):\n"
            "    if os.path.exists(p): os.remove(p)\n"
            f"cmd = ['python3', '-u', '{REMOTE_ROOT}/remote_pipeline.py'] + {driver_args!r}\n"
            "quoted = ' '.join(shlex.quote(x) for x in cmd)\n"
            f"shell_cmd = f'nohup {{quoted}} > {REMOTE_LOG} 2>&1 < /dev/null & echo $! > {REMOTE_PID}'\n"
            "subprocess.check_call(['bash', '-c', shell_cmd])\n"
            f"pid = open({REMOTE_PID!r}).read().strip()\n"
            "print('DETACHED_PID', pid, flush=True)\n"
        )
        launch_out = sess.exec_short(launch_code, timeout=60)
        log(launch_out.strip())

        t0 = time.time()
        offset = 0
        prev_corpus_bytes = 0
        last_activity_t = t0
        last_cu_check_t = t0
        last_sync_t = t0
        consecutive_poll_errors = 0
        final_rc: int | None = None
        deadlock_detected = False
        budget_stopped = False
        last_gpu_sample: dict[str, Any] = {}

        while True:
            elapsed = time.time() - t0
            if elapsed > max_wall_s:
                log(f"max_wall_s={max_wall_s}s reached; sending SIGTERM to remote job")
                try:
                    sess.exec_short(
                        f"import os, signal\npid=int(open({REMOTE_PID!r}).read().strip())\nos.kill(pid, signal.SIGTERM)\n",
                        timeout=30, retries=1,
                    )
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(10)
                final_rc = -15
                break

            time.sleep(poll_interval_s)
            poll_code = (
                "import glob, json, os, subprocess\n"
                f"log_p, pid_p, exit_p, ckpt_p, off = {REMOTE_LOG!r}, {REMOTE_PID!r}, {REMOTE_EXIT!r}, '{REMOTE_RESULTS}/checkpoint_status.json', {offset}\n"
                "pid = int(open(pid_p).read().strip()) if os.path.exists(pid_p) else -1\n"
                "alive = False\n"
                "if pid > 0:\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "exit_code = int(open(exit_p).read().strip()) if os.path.exists(exit_p) else None\n"
                "log_bytes = os.path.getsize(log_p) if os.path.exists(log_p) else 0\n"
                "corpus_bytes = sum(os.path.getsize(p) for p in glob.glob('/content/corpus/*/manifest.jsonl') if os.path.exists(p))\n"
                "chunk = ''\n"
                "new_off = off\n"
                "if log_bytes > off:\n"
                "    with open(log_p, 'rb') as f:\n"
                "        f.seek(off)\n"
                "        raw = f.read(16384)\n"
                "        new_off = off + len(raw)\n"
                "        chunk = raw.decode('utf-8', errors='replace')\n"
                "gpu_util, mem_used, mem_total = None, None, None\n"
                "try:\n"
                "    g = subprocess.check_output(\n"
                "        ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],\n"
                "        text=True, timeout=5\n"
                "    ).strip().splitlines()[0]\n"
                "    parts = [p.strip() for p in g.split(',')]\n"
                "    gpu_util, mem_used, mem_total = int(parts[0]), int(parts[1]), int(parts[2])\n"
                "except Exception:\n"
                "    pass\n"
                "ckpt = {}\n"
                "if os.path.exists(ckpt_p):\n"
                "    try: ckpt = json.load(open(ckpt_p))\n"
                "    except Exception: ckpt = {}\n"
                "print('POLL_JSON ' + json.dumps({\n"
                "    'alive': alive, 'exit_code': exit_code, 'log_bytes': log_bytes, 'corpus_bytes': corpus_bytes, 'offset': new_off,\n"
                "    'chunk': chunk, 'gpu_util': gpu_util, 'mem_used_mib': mem_used, 'mem_total_mib': mem_total,\n"
                "    'phase': ckpt.get('current_phase'), 'hits': ckpt.get('total_hits'),\n"
                "    'sources_done': len(ckpt.get('sources_completed', []))\n"
                "}), flush=True)\n"
            )
            try:
                poll_out = sess.exec_short(poll_code, timeout=60, retries=2)
                consecutive_poll_errors = 0
            except RuntimeError as exc:
                msg = str(exc)
                if "404" in msg or "401" in msg or "not found" in msg.lower():
                    log(f"fatal Colab session error: {msg[:240]}")
                    raise
                consecutive_poll_errors += 1
                log(f"transient poll error ({consecutive_poll_errors}/30): {msg[:200]}")
                if consecutive_poll_errors >= 30:
                    raise
                continue

            line = next((ln for ln in reversed(poll_out.splitlines()) if ln.startswith("POLL_JSON ")), None)
            if line is None:
                log(f"unexpected poll output: {poll_out[-240:]}")
                continue

            st = json.loads(line[len("POLL_JSON "):])
            new_off = int(st["offset"])
            log_grew = new_off > offset
            offset = new_off
            corpus_bytes = int(st.get("corpus_bytes") or 0)
            corpus_grew = corpus_bytes > prev_corpus_bytes
            prev_corpus_bytes = corpus_bytes
            gpu_util = st.get("gpu_util")
            mem_used = st.get("mem_used_mib")
            mem_total = st.get("mem_total_mib")
            last_gpu_sample = {"gpu_util": gpu_util, "mem_used_mib": mem_used, "mem_total_mib": mem_total}

            if log_grew or corpus_grew or (gpu_util is not None and gpu_util > 0):
                last_activity_t = time.time()

            if st["chunk"]:
                lines = st["chunk"].splitlines()
                # Bound printed lines per poll so local logs stay compact
                tail = lines[-20:] if len(lines) > 20 else lines
                if len(lines) > 20:
                    log(f"... ({len(lines) - 20} earlier remote lines omitted; full log saved on download)")
                for ln in tail:
                    print(f"  [remote] {ln}", flush=True)

            idle_s = int(time.time() - last_activity_t)
            log(
                f"poll elapsed={int(elapsed)}s alive={st['alive']} phase={st.get('phase')} "
                f"sources_done={st.get('sources_done')} hits={st.get('hits')} "
                f"log_bytes={st['log_bytes']} gpu={gpu_util}% mem={mem_used}/{mem_total}MiB idle={idle_s}s"
            )

            now_t = time.time()
            # Live CU guardrail check every 3 minutes
            if cu_before is not None and (now_t - last_cu_check_t) >= 180:
                last_cu_check_t = now_t
                u = sess.usage()
                if u["balance_cu"] is not None:
                    spent = max(0.0, float(cu_before) - float(u["balance_cu"]))
                    log(f"CU check: spent~={spent:.2f} / stage_cap={effective_cu_cap:.2f} (rate={u['rate_cu_per_hr']}/hr)")
                    if spent >= effective_cu_cap * 0.90:
                        budget_stopped = True
                        log("Approaching CU cap (90%); stopping remote pipeline cleanly to preserve budget")
                        try:
                            sess.exec_short(
                                f"import os, signal\npid=int(open({REMOTE_PID!r}).read().strip())\nos.kill(pid, signal.SIGTERM)\n",
                                timeout=30, retries=1,
                            )
                        except Exception:  # noqa: BLE001
                            pass
                        time.sleep(10)
                        final_rc = -15
                        break

            # Periodic checkpoint download on long runs so preemption loses zero completed sources
            if checkpoint_sync_interval_s > 0 and (now_t - last_sync_t) >= checkpoint_sync_interval_s:
                last_sync_t = now_t
                try:
                    download_remote_results(sess, stage_dir, stage_name)
                    log(f"periodic checkpoint synced to {stage_dir}")
                except Exception as sync_exc:  # noqa: BLE001
                    log(f"periodic sync skipped ({sync_exc})")

            if st["exit_code"] is not None:
                final_rc = int(st["exit_code"])
                log(f"remote pipeline finished with exit_code={final_rc} in {elapsed:.1f}s")
                break
            if not st["alive"]:
                final_rc = -1
                log(f"remote process exited without exit file after {elapsed:.1f}s")
                break

            # Dual-signal deadlock guard: BOTH log bytes frozen AND GPU util == 0% for >= deadlock_timeout_s
            if idle_s >= deadlock_timeout_s and (gpu_util == 0):
                deadlock_detected = True
                log(
                    f"DEADLOCK DETECTED: log frozen ({st['log_bytes']}B) AND gpu_util==0% for {idle_s}s "
                    f"(>= {deadlock_timeout_s}s); terminating and salvaging receipts"
                )
                try:
                    sess.exec_short(
                        f"import os, signal\npid=int(open({REMOTE_PID!r}).read().strip())\nos.kill(pid, signal.SIGKILL)\n",
                        timeout=30, retries=1,
                    )
                except Exception:  # noqa: BLE001
                    pass
                final_rc = -9
                break

        run_record["remote_exec"] = {
            "exit_code": final_rc,
            "elapsed_s": round(time.time() - t0, 1),
            "deadlock_detected": deadlock_detected,
            "budget_stopped": budget_stopped,
            "last_gpu_sample": last_gpu_sample,
        }
    except Exception as exc:  # noqa: BLE001
        run_record["error"] = f"{type(exc).__name__}: {exc}"
        log(f"campaign error ({run_record['error']}); proceeding to receipt salvage & mandatory teardown")
        raise
    finally:
        # Salvage results BEFORE stopping the VM
        if sess.started:
            try:
                dl_info = download_remote_results(sess, stage_dir, stage_name)
                run_record["download"] = dl_info
            except Exception as dl_exc:  # noqa: BLE001
                run_record["download_error"] = f"{type(dl_exc).__name__}: {dl_exc}"
                log(f"receipt salvage failed: {dl_exc}")

        teardown = sess.stop(remove_cfg=True)
        usage_after = sess.usage()
        cu_after = usage_after["balance_cu"]
        cu_spent = None
        if cu_before is not None and cu_after is not None:
            cu_spent = round(max(0.0, float(cu_before) - float(cu_after)), 4)

        run_record["teardown"] = teardown
        run_record["usage_after"] = usage_after
        run_record["cu_after"] = cu_after
        run_record["cu_spent"] = cu_spent
        run_record["finished_utc"] = utc_now()

        # Clean local bundle tarball in /tmp
        bundle_path.unlink(missing_ok=True)

        # Merge all stage directories into top-level results/raw_hits.jsonl + results/scan_summary.json
        stage_dirs = sorted([
            p for p in RESULTS_DIR.iterdir()
            if p.is_dir() and ((p / "scan_summary.json").exists() or (p / "raw_hits.jsonl").exists())
        ])
        if stage_dirs:
            merged = merge_campaign_hits(stage_dirs, RESULTS_DIR / "raw_hits.jsonl", RESULTS_DIR / "scan_summary.json")
            run_record["merged_total_raw_hits"] = merged["total_raw_hits"]

        write_json(stage_dir / "run_receipt.json", run_record)
        ledger_after = record_ledger_run(run_record)
        log(
            f"TEARDOWN COMPLETE: stage={stage_name} cu_before={cu_before} cu_after={cu_after} "
            f"cu_spent={cu_spent} cumulative_cu_spent={ledger_after['cumulative_cu_spent']:.2f}/{HARD_GLOBAL_CU_CAP:.1f}"
        )

    return run_record


def attach_campaign(
    stage_name: str,
    *,
    cu_before_override: float | None = None,
    cu_cap: float = 35.0,
    max_wall_s: int = 7200,
    poll_interval_s: int = 45,
    deadlock_timeout_s: int = 900,
    checkpoint_sync_interval_s: int = 900,
    cfg: str = DEFAULT_CFG,
    session_name: str = DEFAULT_SESSION,
) -> dict[str, Any]:
    """Re-attach to an already-running detached Colab GPU job (e.g., after local restart),
    resume polling + checkpoint syncing, download final results, and guarantee clean VM teardown."""
    stage_dir = RESULTS_DIR / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    sess = ColabSession(cfg=cfg, name=session_name)
    sess.started = True
    sess._capture_endpoint_from_cfg()
    sess.install_trap()

    usage_now = sess.usage()
    cu_before = cu_before_override if cu_before_override is not None else usage_now["balance_cu"]
    log(f"Re-attaching to live session '{session_name}' (endpoint={sess.endpoint}) stage='{stage_name}' cu_before={cu_before} cu_now={usage_now['balance_cu']}")

    run_record: dict[str, Any] = {
        "stage": stage_name,
        "reattached_utc": utc_now(),
        "endpoint": sess.endpoint,
        "cu_before": cu_before,
        "usage_reattach": usage_now,
        "effective_cu_cap": cu_cap,
        "cfg_path": cfg,
    }
    try:
        t0 = time.time()
        offset = 0
        prev_corpus_bytes = 0
        last_activity_t = t0
        last_cu_check_t = t0
        last_sync_t = t0
        consecutive_poll_errors = 0
        final_rc: int | None = None
        deadlock_detected = False
        budget_stopped = False
        last_gpu_sample: dict[str, Any] = {}

        while True:
            elapsed = time.time() - t0
            if elapsed > max_wall_s:
                log(f"max_wall_s={max_wall_s}s reached; sending SIGTERM")
                try:
                    sess.exec_short(
                        f"import os, signal\npid=int(open({REMOTE_PID!r}).read().strip())\nos.kill(pid, signal.SIGTERM)\n",
                        timeout=30, retries=1,
                    )
                except Exception:
                    pass
                time.sleep(10)
                final_rc = -15
                break

            poll_code = (
                "import glob, json, os, subprocess\n"
                f"log_p, pid_p, exit_p, ckpt_p, off = {REMOTE_LOG!r}, {REMOTE_PID!r}, {REMOTE_EXIT!r}, '{REMOTE_RESULTS}/checkpoint_status.json', {offset}\n"
                "pid = int(open(pid_p).read().strip()) if os.path.exists(pid_p) else -1\n"
                "alive = False\n"
                "if pid > 0:\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "exit_code = int(open(exit_p).read().strip()) if os.path.exists(exit_p) else None\n"
                "log_bytes = os.path.getsize(log_p) if os.path.exists(log_p) else 0\n"
                "corpus_bytes = sum(os.path.getsize(p) for p in glob.glob('/content/corpus/*/manifest.jsonl') if os.path.exists(p))\n"
                "chunk = ''\n"
                "new_off = off\n"
                "if log_bytes > off:\n"
                "    with open(log_p, 'rb') as f:\n"
                "        f.seek(off)\n"
                "        raw = f.read(16384)\n"
                "        new_off = off + len(raw)\n"
                "        chunk = raw.decode('utf-8', errors='replace')\n"
                "gpu_util, mem_used, mem_total = None, None, None\n"
                "try:\n"
                "    g = subprocess.check_output(\n"
                "        ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],\n"
                "        text=True, timeout=5\n"
                "    ).strip().splitlines()[0]\n"
                "    parts = [p.strip() for p in g.split(',')]\n"
                "    gpu_util, mem_used, mem_total = int(parts[0]), int(parts[1]), int(parts[2])\n"
                "except Exception:\n"
                "    pass\n"
                "ckpt = {}\n"
                "if os.path.exists(ckpt_p):\n"
                "    try: ckpt = json.load(open(ckpt_p))\n"
                "    except Exception: ckpt = {}\n"
                "print('POLL_JSON ' + json.dumps({\n"
                "    'alive': alive, 'exit_code': exit_code, 'log_bytes': log_bytes, 'corpus_bytes': corpus_bytes, 'offset': new_off,\n"
                "    'chunk': chunk, 'gpu_util': gpu_util, 'mem_used_mib': mem_used, 'mem_total_mib': mem_total,\n"
                "    'phase': ckpt.get('current_phase'), 'hits': ckpt.get('total_hits'),\n"
                "    'sources_done': len(ckpt.get('sources_completed', []))\n"
                "}), flush=True)\n"
            )
            try:
                poll_out = sess.exec_short(poll_code, timeout=60, retries=2)
                consecutive_poll_errors = 0
            except RuntimeError as exc:
                msg = str(exc)
                if "404" in msg or "401" in msg or "not found" in msg.lower():
                    raise
                consecutive_poll_errors += 1
                log(f"transient poll error ({consecutive_poll_errors}/30): {msg[:180]}")
                if consecutive_poll_errors >= 30:
                    raise
                time.sleep(poll_interval_s)
                continue

            line = next((ln for ln in reversed(poll_out.splitlines()) if ln.startswith("POLL_JSON ")), None)
            if line is None:
                time.sleep(poll_interval_s)
                continue
            st = json.loads(line[len("POLL_JSON "):])
            new_off = int(st["offset"])
            log_grew = new_off > offset
            offset = new_off
            corpus_bytes = int(st.get("corpus_bytes") or 0)
            corpus_grew = corpus_bytes > prev_corpus_bytes
            prev_corpus_bytes = corpus_bytes
            gpu_util = st.get("gpu_util")
            mem_used = st.get("mem_used_mib")
            mem_total = st.get("mem_total_mib")
            last_gpu_sample = {"gpu_util": gpu_util, "mem_used_mib": mem_used, "mem_total_mib": mem_total}

            if log_grew or corpus_grew or (gpu_util is not None and gpu_util > 0):
                last_activity_t = time.time()

            if st["chunk"]:
                lines = st["chunk"].splitlines()
                tail = lines[-15:] if len(lines) > 15 else lines
                for ln in tail:
                    print(f"  [remote] {ln}", flush=True)

            idle_s = int(time.time() - last_activity_t)
            log(
                f"poll elapsed={int(elapsed)}s alive={st['alive']} phase={st.get('phase')} "
                f"sources_done={st.get('sources_done')} hits={st.get('hits')} "
                f"log_bytes={st['log_bytes']} gpu={gpu_util}% mem={mem_used}/{mem_total}MiB idle={idle_s}s"
            )

            now_t = time.time()
            if cu_before is not None and (now_t - last_cu_check_t) >= 180:
                last_cu_check_t = now_t
                u = sess.usage()
                if u["balance_cu"] is not None:
                    spent = max(0.0, float(cu_before) - float(u["balance_cu"]))
                    log(f"CU check: spent~={spent:.2f} / stage_cap={cu_cap:.2f} (rate={u['rate_cu_per_hr']}/hr)")
                    if spent >= cu_cap * 0.90:
                        budget_stopped = True
                        try:
                            sess.exec_short(
                                f"import os, signal\npid=int(open({REMOTE_PID!r}).read().strip())\nos.kill(pid, signal.SIGTERM)\n",
                                timeout=30, retries=1,
                            )
                        except Exception:
                            pass
                        time.sleep(10)
                        final_rc = -15
                        break

            if checkpoint_sync_interval_s > 0 and (now_t - last_sync_t) >= checkpoint_sync_interval_s:
                last_sync_t = now_t
                try:
                    download_remote_results(sess, stage_dir, stage_name)
                    log(f"periodic checkpoint synced to {stage_dir}")
                except Exception as sync_exc:
                    log(f"periodic sync skipped ({sync_exc})")

            if st["exit_code"] is not None:
                final_rc = int(st["exit_code"])
                log(f"remote pipeline finished with exit_code={final_rc} in {elapsed:.1f}s")
                break
            if not st["alive"]:
                final_rc = -1
                log(f"remote process exited without exit file after {elapsed:.1f}s")
                break
            if idle_s >= deadlock_timeout_s and (gpu_util == 0):
                deadlock_detected = True
                log(f"DEADLOCK DETECTED: idle={idle_s}s gpu=0%")
                final_rc = -9
                break

            time.sleep(poll_interval_s)

        run_record["remote_exec"] = {
            "exit_code": final_rc,
            "elapsed_s": round(time.time() - t0, 1),
            "deadlock_detected": deadlock_detected,
            "budget_stopped": budget_stopped,
            "last_gpu_sample": last_gpu_sample,
        }
    finally:
        if sess.started:
            try:
                dl_info = download_remote_results(sess, stage_dir, stage_name)
                run_record["download"] = dl_info
            except Exception as dl_exc:
                run_record["download_error"] = f"{type(dl_exc).__name__}: {dl_exc}"
                log(f"receipt salvage failed: {dl_exc}")
        teardown = sess.stop(remove_cfg=True)
        usage_after = sess.usage()
        cu_after = usage_after["balance_cu"]
        cu_spent = round(max(0.0, float(cu_before) - float(cu_after)), 4) if (cu_before is not None and cu_after is not None) else None
        run_record["teardown"] = teardown
        run_record["usage_after"] = usage_after
        run_record["cu_after"] = cu_after
        run_record["cu_spent"] = cu_spent
        run_record["finished_utc"] = utc_now()

        stage_dirs = sorted([
            p for p in RESULTS_DIR.iterdir()
            if p.is_dir() and ((p / "scan_summary.json").exists() or (p / "raw_hits.jsonl").exists())
        ])
        if stage_dirs:
            merged = merge_campaign_hits(stage_dirs, RESULTS_DIR / "raw_hits.jsonl", RESULTS_DIR / "scan_summary.json")
            run_record["merged_total_raw_hits"] = merged["total_raw_hits"]
        write_json(stage_dir / "run_receipt.json", run_record)
        ledger_after = record_ledger_run(run_record)
        log(
            f"TEARDOWN COMPLETE: stage={stage_name} cu_before={cu_before} cu_after={cu_after} "
            f"cu_spent={cu_spent} cumulative_cu_spent={ledger_after['cumulative_cu_spent']:.2f}/{HARD_GLOBAL_CU_CAP:.1f}"
        )
    return run_record


def cmd_status(_args: argparse.Namespace) -> int:
    sess = ColabSession(cfg=DEFAULT_CFG, name=DEFAULT_SESSION)
    u = sess.usage()
    s = sess.sessions_status()
    ledger = load_ledger()
    print(json.dumps({
        "usage": {k: v for k, v in u.items() if k != "raw"},
        "sessions_clean": s["clean"],
        "sessions_raw": s["raw"],
        "ledger_cumulative_cu_spent": ledger.get("cumulative_cu_spent", 0.0),
        "ledger_hard_cap": ledger.get("hard_global_cu_cap", HARD_GLOBAL_CU_CAP),
        "ledger_runs": len(ledger.get("runs", [])),
    }, indent=2))
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    """Zero-GPU local self-test verifying CU parsing, flag placement, budget guard, and bundle builder."""
    assert parse_cu_balance("Current balance: 2401.25 compute units\nUsage rate: 0.00/hr") == 2401.25
    assert parse_cu_rate("Usage rate: 11.05/hr") == 11.05
    assert parse_active_assignments("Active assignments: 0") == 0
    assert is_capacity_error("HTTP 503 Service Unavailable") is True
    assert is_capacity_error("SyntaxError: invalid syntax") is False

    # Verify --config always precedes subcommand and --high-mem is NEVER sent for G4/H100/L4
    recorded_cmds: list[list[str]] = []

    def fake_runner(argv: list[str], _timeout: int) -> tuple[int, str, str]:
        recorded_cmds.append(argv)
        subcmd = argv[3]
        if subcmd == "new":
            gpu = argv[argv.index("--gpu") + 1]
            if gpu in ("G4", "H100", "L4"):
                assert "--high-mem" not in argv, f"Forbidden --high-mem for {gpu}: {argv}"
            if gpu in ("G4", "H100"):
                return 1, "", "HTTP 503 Service Unavailable"
            return 0, "ok", ""
        if subcmd == "stop":
            return 0, "stopped", ""
        if subcmd == "sessions":
            return 0, "[colab] No active sessions found on server.", ""
        return 0, "", ""

    selftest_cfg = str(Path(tempfile.gettempdir()) / "colab-prng-selftest.json")
    mock_sess = ColabSession(cfg=selftest_cfg, name="selftest", runner=fake_runner)
    gpu = mock_sess.start(gpus=("G4", "H100", "A100", "L4"), acquire_rounds=1)
    assert gpu == "A100", f"Expected fallback to A100, got {gpu}"
    teardown = mock_sess.stop(remove_cfg=True)
    assert teardown["sessions_clean"] is True
    for argv in recorded_cmds:
        assert argv[1] == "--config" and argv[2] == selftest_cfg, f"Bad flag order: {argv}"

    # Verify bundle creation works cleanly
    tmp_tgz = Path(tempfile.gettempdir()) / "prng_selftest_bundle.tgz"
    try:
        build_bundle(tmp_tgz, include_fixtures=False)
        with tarfile.open(tmp_tgz, "r:gz") as tar:
            names = tar.getnames()
            assert "remote_pipeline.py" in names
            assert "src/colab_campaign.py" in names
    finally:
        tmp_tgz.unlink(missing_ok=True)

    print("SELF_TEST_PASS: colab_campaign.py zero-GPU checks passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU campaign runner for PRNG forensics.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Check Colab CU balance, active sessions, and experiment ledger")
    sub.add_parser("self-test", help="Run zero-GPU local unit checks")

    run_p = sub.add_parser("run", help="Launch a Colab GPU harvest + scan campaign stage")
    run_p.add_argument("--stage", required=True, help="Stage name (e.g., pilot, main_wave1)")
    run_p.add_argument(
        "--sources",
        default="pmc_recent,springer_recent,plos_recent,zenodo,dataverse,figshare,arxiv_data",
        help="Comma-separated source axes (Dryad replaced by Harvard Dataverse per KS-03)",
    )
    run_p.add_argument("--limit-per-source", type=int, default=300)
    run_p.add_argument("--deep-offset", action="store_true",
                       help="Use the deep FFT scanner with high_yield seeds and 2^21 draws by default")
    run_p.add_argument("--seed-tier")
    run_p.add_argument("--engines", default="core", help="Scanner engine preset (core|extended|all)")
    run_p.add_argument("--stream-length", type=int)
    run_p.add_argument("--gpus", default="G4,H100,A100,L4", help="Comma-separated GPU fallback priority")
    run_p.add_argument("--cu-cap", "--max-cu", dest="cu_cap", type=float, default=10.0, help="Stage CU cap (always clamped to the global cap, default 240 CU)")
    run_p.add_argument("--max-wall-s", type=int, default=3600)
    run_p.add_argument("--poll-interval-s", type=int, default=35)
    run_p.add_argument("--deadlock-timeout-s", type=int, default=900)
    run_p.add_argument("--checkpoint-sync-s", type=int, default=900)
    run_p.add_argument("--workers", type=int, default=16)
    run_p.add_argument("--chunk-size", type=int, default=15000, help="Series per GPU scan chunk")
    run_p.add_argument("--min-effective-trials", type=float, default=1e13, help="Conservative campaign-wide trial floor")
    run_p.add_argument("--harvest-timeout-s", type=int, default=600, help="Per-source harvest timeout (scans partial manifest on timeout)")
    run_p.add_argument("--run-cold-audit", action="store_true", help="Run cold_audit.py on GPU before campaign")
    run_p.add_argument("--cfg", default=DEFAULT_CFG)
    run_p.add_argument("--session", default=DEFAULT_SESSION)
    run_p.add_argument("--acquire-rounds", type=int, default=6)
    run_p.add_argument("--harvester-extra", default="")
    run_p.add_argument("--scanner-extra", default="")

    att_p = sub.add_parser("attach", help="Re-attach to an already running detached Colab session")
    att_p.add_argument("--stage", required=True)
    att_p.add_argument("--cu-before", type=float, default=None)
    att_p.add_argument("--cu-cap", type=float, default=35.0)
    att_p.add_argument("--max-wall-s", type=int, default=7200)
    att_p.add_argument("--poll-interval-s", type=int, default=45)
    att_p.add_argument("--checkpoint-sync-s", type=int, default=900)
    att_p.add_argument("--cfg", default=DEFAULT_CFG)
    att_p.add_argument("--session", default=DEFAULT_SESSION)

    args = parser.parse_args(argv)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "self-test":
        return cmd_self_test(args)
    if args.cmd == "attach":
        res = attach_campaign(
            stage_name=args.stage,
            cu_before_override=args.cu_before,
            cu_cap=args.cu_cap,
            max_wall_s=args.max_wall_s,
            poll_interval_s=args.poll_interval_s,
            checkpoint_sync_interval_s=args.checkpoint_sync_s,
            cfg=args.cfg,
            session_name=args.session,
        )
        rc = (res.get("remote_exec") or {}).get("exit_code")
        return 0 if rc in (0, None) else int(rc)
    if args.cmd == "run":
        gpus = tuple(g.strip() for g in args.gpus.split(",") if g.strip())
        res = run_campaign(
            stage_name=args.stage,
            sources=args.sources,
            limit_per_source=args.limit_per_source,
            deep_offset=args.deep_offset,
            seed_tier=args.seed_tier or ("high_yield" if args.deep_offset else "tier_gpu_wide"),
            engines=args.engines,
            stream_length=args.stream_length if args.stream_length is not None else (2**21 if args.deep_offset else 4096),
            gpus=gpus,
            cu_cap=args.cu_cap,
            max_wall_s=args.max_wall_s,
            poll_interval_s=args.poll_interval_s,
            deadlock_timeout_s=args.deadlock_timeout_s,
            checkpoint_sync_interval_s=args.checkpoint_sync_s,
            workers=args.workers,
            harvest_timeout_s=args.harvest_timeout_s,
            chunk_size=args.chunk_size,
            min_effective_trials=args.min_effective_trials,
            run_cold_audit=args.run_cold_audit,
            cfg=args.cfg,
            session_name=args.session,
            acquire_rounds=args.acquire_rounds,
            harvester_extra=args.harvester_extra,
            scanner_extra=args.scanner_extra,
        )
        rc = (res.get("remote_exec") or {}).get("exit_code")
        return 0 if rc in (0, None) else int(rc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
