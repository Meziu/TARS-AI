"""
torcs_process.py
────────────────
Manages the TORCS Wine subprocess across RL episodes.
Usage
─────
    from torcs_process import TORCSProcess
    torcs = TORCSProcess("run_torcs.sh")
    torcs.start()          # spawn before connecting
    ...                    # run episode
    torcs.stop()           # kill if still alive
"""

import atexit
import os
import signal
import subprocess
import time

TORCS_SCRIPT = "run_torcs.sh"
STARTUP_WAIT = 1.0  # seconds to let TORCS/Wine initialise before connecting
STOP_TIMEOUT = 3.0  # seconds to wait for graceful exit before SIGKILL


class TORCSProcess:
    def __init__(self, script: str = TORCS_SCRIPT, startup_wait: float = STARTUP_WAIT):
        self.script = os.path.abspath(script)
        self.startup_wait = startup_wait
        self._proc: subprocess.Popen | None = None

        # Ensure TORCS is killed even if the Python process is terminated
        # ungracefully (Ctrl+C, SIGTERM, uncaught exception, etc.)
        atexit.register(self.stop)
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    # ── signal handling ───────────────────────────────────────────────────────
    def _handle_signal(self, signum, frame):
        """Kill TORCS cleanly, then re-raise so the process exits normally."""
        print(f"\n[TORCS] Signal {signum} received — shutting down …")
        self.stop()
        # Restore the default handler and re-raise so callers (e.g. main) get
        # a proper KeyboardInterrupt / SystemExit rather than a silent hang.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    # ── public ────────────────────────────────────────────────────────────────
    def start(self) -> None:
        """Spawn run_torcs.sh and wait for Wine/TORCS to come up."""
        self.stop()  # make sure nothing is leftover from a previous episode
        print(f"[TORCS] Starting → {self.script}")
        self._proc = subprocess.Popen(
            ["bash", self.script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid,  # own process group so we can kill the tree
        )
        time.sleep(self.startup_wait)
        if not self.is_alive():
            raise RuntimeError(
                f"[TORCS] Process exited immediately (rc={self._proc.returncode}). "
                "Check run_torcs.sh and Wine."
            )
        print(f"[TORCS] Running  (pid={self._proc.pid})")

    def stop(self) -> None:
        """Gracefully stop TORCS; SIGKILL the whole process group if it lingers."""
        if self._proc is None:
            return
        if self._proc.poll() is not None:
            # already exited on its own (e.g. wtorcs -r finished the race)
            print(f"[TORCS] Exited cleanly (rc={self._proc.returncode})")
            self._proc = None
            return

        # Try SIGTERM first
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            self._proc.wait(timeout=STOP_TIMEOUT)
            print("[TORCS] Stopped (SIGTERM)")
        except subprocess.TimeoutExpired:
            # Hard-kill the whole process group (catches Wine child processes too)
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                print("[TORCS] Killed  (SIGKILL)")
            except ProcessLookupError:
                pass
        except ProcessLookupError:
            pass  # already gone

        self._proc = None

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ── context manager support ───────────────────────────────────────────────
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()
