"""Locate the shared observed-map CPU tools in a checkout or installed wheel."""

import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path


def run(argv):
    script = (
        Path(__file__).resolve().parents[2] / "tools" / "publish_instance_splits.py"
    )
    if not script.is_file():
        package = distribution("revemap")
        for file in package.files or ():
            if (
                str(file)
                .replace("\\", "/")
                .endswith("share/revemap/observed/publish_instance_splits.py")
            ):
                script = Path(package.locate_file(file))
                break
    if not script.is_file():
        raise FileNotFoundError("Reinstall ReVeMap with the observed-map CPU tools")
    return subprocess.run([sys.executable, str(script), *argv], check=False).returncode


def main(argv=None):
    """Forward the external tool's exit status for both Python and console entry points."""
    raise SystemExit(run(sys.argv[1:] if argv is None else argv))
