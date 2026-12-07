"""Package only current RAG runs, native evidence and annotation files for hosting."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def package(root=ROOT):
    root = Path(root)
    output = root / 'outputs/cloud/DFARag-cloud.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {p for p in (root / 'annotate_server').rglob('*') if p.is_file()
             and '__pycache__' not in p.parts and 'tests' not in p.parts
             and p.suffix in ('.py', '.html', '.js', '.css', '.json')
             and p.name != '.cloud_credentials.json'}
    files.add(root / 'judge_run/gold_support.json')
    # Preserve the canonical source data without generating new answers or scores.
    for method, backend in [('Raptor', 'raptor'), ('Vector', 'vector'), ('HippoRag', 'hipporag')]:
        work = root / 'judge_run/runs' / method
        if not (work / 'input.json').is_file():
            continue
        files.update(p for p in work.glob('out.mtrag*.json') if p.is_file())
        files.add(work / 'input.json')
        files.update((work / 'annotations').glob('*.json'))
        files.update((root / 'Annotate_result' / method).glob(f'annotations_{method}_*.json'))
        native = root / 'dataset/multi-turn3' / (backend + '.jsonl')
        if native.is_file():
            files.add(native)
    total = sum(p.stat().st_size for p in files)
    # Allow room for annotation backups and PythonAnywhere's own account files.
    if total > 350 * 1024 ** 2:
        raise SystemExit('Package would leave insufficient free disk space on a 512 MiB account.')
    inventory = []
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):
            raw = path.read_bytes()
            relative = path.relative_to(root).as_posix()
            archive.writestr('DFARag/' + relative, raw)
            inventory.append({'file': relative, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
        archive.writestr('DFARag/cloud_package_manifest.json', json.dumps(inventory, indent=2))
    print(f'{output}: {output.stat().st_size / 1024**2:.1f} MiB zipped, {total / 1024**2:.1f} MiB extracted; {len(files)} files')
    return output


if __name__ == '__main__':
    package()
