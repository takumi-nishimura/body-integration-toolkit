"""Paths to the standard configs and model files in a checkout or installation."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = PACKAGE_DIR.parent.parent
CHECKOUT = (
    _SOURCE_ROOT
    if PACKAGE_DIR.parent.name == "src"
    and (_SOURCE_ROOT / "pyproject.toml").is_file()
    and not (PACKAGE_DIR / "configs").is_dir()
    else None
)
RESOURCE_ROOT = CHECKOUT or PACKAGE_DIR
DEFAULT_MODELS = RESOURCE_ROOT / "models"


def config_path(path: Path) -> Path:
    """Resolve a missing repository-relative config against the installed bundle."""
    if (
        path.is_relative_to("configs")
        and ".." not in path.parts
        and not (path.exists() or path.is_symlink())
    ):
        bundled = RESOURCE_ROOT / path
        if bundled.is_file():
            return bundled
    return path
