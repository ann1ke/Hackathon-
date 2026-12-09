"""Set up the project environment and start Streamlit for both platform launchers."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    if sys.version_info < (3, 11):
        sys.exit("This app needs Python 3.11 or newer. Python 3.12 is recommended.")
    root = Path(__file__).resolve().parent
    os.chdir(root)
    env = root / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)

    # Repeat setup when dependencies, the checkout location or the launcher change.
    digest = hashlib.sha256()
    for part in (str(root).encode(), (root / "pyproject.toml").read_bytes(), Path(__file__).read_bytes()):
        digest.update(part)
    marker = env / ".app-install"
    if not marker.exists() or marker.read_text() != digest.hexdigest():
        print("Installing the app into its local Python environment...", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "-e", ".[app]", "synthpop-py==1.0.0"], check=True)
        marker.write_text(digest.hexdigest())

    return subprocess.call([str(python), "-m", "streamlit", "run", "app.py", *sys.argv[1:]])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(f"Setup failed (exit {error.returncode}). See the error above, then rerun the launcher.")
    except KeyboardInterrupt:
        sys.exit(130)
