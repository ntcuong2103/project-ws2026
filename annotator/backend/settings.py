"""Required, external data paths for the course review app."""

import os
from pathlib import Path


def required_path(name: str) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Set {name}; see annotator/README.md for setup instructions")
    return Path(value).expanduser().resolve()


IMAGE_ROOT = required_path("ANNOTATOR_IMAGE_ROOT")
LABELS_ROOT = required_path("ANNOTATOR_LABELS_ROOT")
LABELS_EDITED_ROOT = required_path("ANNOTATOR_LABELS_EDITED_ROOT")

for name, path in (("ANNOTATOR_IMAGE_ROOT", IMAGE_ROOT), ("ANNOTATOR_LABELS_ROOT", LABELS_ROOT)):
    if not path.is_dir():
        raise RuntimeError(f"{name} must name an existing directory: {path}")

for source in (IMAGE_ROOT, LABELS_ROOT):
    if (LABELS_EDITED_ROOT == source or source in LABELS_EDITED_ROOT.parents
            or LABELS_EDITED_ROOT in source.parents):
        raise RuntimeError("ANNOTATOR_LABELS_EDITED_ROOT must not overlap either input directory")

# Validate before creating anything, and never write into the shared benchmark.
if LABELS_EDITED_ROOT.is_relative_to(Path("/data/shared/project2026")):
    raise RuntimeError("ANNOTATOR_LABELS_EDITED_ROOT must not be in the read-only shared dataset")
try:
    LABELS_EDITED_ROOT.mkdir(parents=True, exist_ok=True)
except OSError as exc:
    raise RuntimeError(f"Cannot create edited-output directory: {LABELS_EDITED_ROOT}") from exc
if not os.access(LABELS_EDITED_ROOT, os.W_OK | os.X_OK):
    raise RuntimeError(f"Edited-output directory is not writable: {LABELS_EDITED_ROOT}")

BBOX_EXPAND_RATIO = 1.2
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
