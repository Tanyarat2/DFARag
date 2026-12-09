"""Shared JSON checkpoint writer with atomic replacement."""
import json
import errno
from pathlib import Path


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + '.tmp')
    serialized = json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + '\n'
    try:
        temp_path.write_text(serialized, encoding='utf-8')
        temp_path.replace(path)
    except OSError as error:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        if error.errno == errno.ENOSPC:
            raise OSError(
                errno.ENOSPC,
                'Disk full while saving a checkpoint. The previous JSON was preserved. '
                'Free disk space before resuming this run.',
                str(path),
            ) from error
        raise
