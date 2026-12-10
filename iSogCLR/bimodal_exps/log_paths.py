"""Keep run logs under the project's logs directory, separate from checkpoints."""
import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def log_directory(output_dir):
    """Mirror project run paths and give external run paths distinct names."""
    output = Path(output_dir).resolve()
    try:
        relative = output.relative_to(PROJECT_ROOT)
    except ValueError:
        digest = hashlib.sha256(str(output).encode()).hexdigest()[:12]
        relative = Path('external') / f'{output.name}-{digest}'
    return PROJECT_ROOT / 'logs' / relative
