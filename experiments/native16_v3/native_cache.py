"""Reuse native stages only after an independently selected identical request."""
from pathlib import Path
import shutil
from common import digest, read, write


def request_for(meta, record, question, pilot):
    number = len(record['turns']) + 1
    return {'task_id': f'{meta["query_id"]}:b2:{number}', 'question': question,
        'history': pilot.answer_history(meta, record['turns']), 'backend': meta['backend'],
        'mtrag_fallback': meta['mtrag_fallback'],
        **{k: meta[k] for k in ('answer_variant', 'answer_system_prompt') if k in meta}}


class NativeStageCache:
    def __init__(self, delegate, meta, folder, source, pilot):
        self.delegate, self.meta, self.folder, self.source, self.pilot = delegate, meta, folder, source, pilot

    def __call__(self, question):
        record, = read(self.folder/'diagnostic_results.json')
        number = len(record['turns']) + 1
        request = request_for(self.meta, record, question, self.pilot)
        source = self.source/'probes'/f'probe_{number:03d}'
        target = self.folder/'probes'/f'probe_{number:03d}'
        if (source/'request.json').is_file() and read(source/'request.json') == request:
            target.mkdir(parents=True, exist_ok=True)
            copied = []
            for path in source.iterdir():
                if path.is_symlink() or not path.is_file() or path.suffix not in ('.json', '.jsonl'):
                    continue
                if path.name == 'worker_error.json' or '.failed-' in path.name or '.incomplete-' in path.name:
                    continue
                destination = target/path.name
                if not destination.exists():
                    shutil.copyfile(path, destination)
                    copied.append(path.name)
            if copied:
                write(target/'cache_reuse.json', {'source': str(source), 'request_sha256': digest(request),
                    'files': sorted(copied), 'policy': 'Exact request/native identity; exposed only after question selection.'})
        return self.delegate(question)
