import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def pytest_configure(config):
    """Create the nested temp directory's parent in a fresh checkout."""
    if config.option.basetemp:
        Path(config.option.basetemp).expanduser().resolve().parent.mkdir(
            parents=True, exist_ok=True
        )
