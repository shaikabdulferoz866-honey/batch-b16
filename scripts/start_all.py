"""Start the NewsPulse API and Streamlit UI together."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    api = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "run_api.py")])
    ui = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "run_ui.py")])
    try:
        api.wait()
        return api.returncode
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in (api, ui):
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
