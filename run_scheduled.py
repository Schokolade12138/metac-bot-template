"""
Starts one tournament run on a personal computer, for a task scheduler.

Keys come from the .env file next to this script. Everything the run leaves behind
goes to local_runs/: one log per day, the run summaries and the Claude spend.
Works with pythonw.exe, so no window opens on Windows.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

FOLDER = Path(__file__).resolve().parent
RUNS = FOLDER / "local_runs"
TIMEOUT_SECONDS = 110 * 60


def main() -> int:
    RUNS.mkdir(exist_ok=True)
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    env = {
        **os.environ,
        "BOT_SPEND_FILE": str(RUNS / "claude.json"),
        "GITHUB_STEP_SUMMARY": str(RUNS / "summary.md"),
        "PYTHONUTF8": "1",
    }
    arguments = sys.argv[1:] or ["--mode", "tournament"]
    started = datetime.now()
    with open(RUNS / f"{started:%Y-%m-%d}.log", "a", encoding="utf-8") as log:
        log.write(f"\n===== {started:%Y-%m-%d %H:%M:%S} {' '.join(arguments)}\n")
        log.flush()
        try:
            code = subprocess.run(
                [str(python), "run_bot.py", *arguments],
                cwd=FOLDER,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=TIMEOUT_SECONDS,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).returncode
        except subprocess.TimeoutExpired:
            log.write("Stopped: the run took too long.\n")
            code = 1
    (RUNS / "last_run.txt").write_text(
        f"started {started:%Y-%m-%d %H:%M:%S}, "
        f"ended {datetime.now():%Y-%m-%d %H:%M:%S}, exit code {code}\n",
        encoding="utf-8",
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
