"""Read human majority labels for display/evaluation, outside model inputs."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=64)
def _read_annotations(path, modified, size):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if isinstance(data, list):
        return None, None, tuple(data)
    if not isinstance(data, dict):
        raise ValueError(f'Invalid annotation container: {path}')
    rows = data.get('annotations')
    if isinstance(rows, dict):
        rows = list(rows.values())
    if not isinstance(rows, list):
        raise ValueError(f'Invalid annotations: {path}')
    return data.get('run'), data.get('annotator'), tuple(rows)


def gold_vote_summary(annotations, entry):
    """Use the project's >=2 votes and strict reviewer-majority policy."""
    method = entry.get('source_run') or entry['source_method']
    votes, reviewers = Counter(), set()
    for path in sorted((Path(annotations) / method).glob(f'annotations_{method}_*.json')):
        stat = path.stat()
        run, annotator, rows = _read_annotations(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        if run is not None and run != method:
            raise ValueError(f'Annotation run mismatch in {path}')
        for row in rows:
            if not isinstance(row, dict):
                continue
            if (row.get('id') != entry.get('conversation_id')
                    or str(row.get('turn')) != str(entry['original_turn'])):
                continue
            reviewer = row.get('annotator') or annotator or path.stem.rsplit('_', 1)[-1]
            if reviewer in reviewers:
                continue
            reviewers.add(reviewer)
            labels = row.get('failure_types') or ([row['failure_type']] if row.get('failure_type') else [])
            votes.update(set(labels))
    labels = {code for code, count in votes.items() if count >= 2 and count > len(reviewers) / 2}
    return {'labels': labels, 'votes': dict(votes), 'reviewers': sorted(reviewers)}
