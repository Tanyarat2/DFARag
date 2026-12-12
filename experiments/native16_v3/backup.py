"""Archive immutable results and paid request caches, excluding rebuildable assets."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

EXCLUDED = {'.cache', '.kernel-cache', 'worker_cache', '__pycache__', 'hippo-source', 'hippo-runtime', 'assets', '.git'}


def backup(source, archive):
    source, archive = source.resolve(), archive.absolute()
    if archive.exists():
        manifest = json.loads(archive.with_suffix('.manifest.json').read_text())
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest['archive_sha256']
        print('Existing backup archive verified:', archive)
        return manifest
    archive.parent.mkdir(parents=True, exist_ok=True)
    hashes, links = {}, {}
    with tarfile.open(archive, 'w:gz', dereference=False) as output:
        for base, dirs, names in os.walk(source, followlinks=False):
            retained = []
            for name in sorted(dirs):
                path = Path(base, name)
                if name in EXCLUDED:
                    continue
                if path.is_symlink():
                    links[str(path.relative_to(source))] = os.readlink(path)
                    output.add(path, arcname=source.name+'/'+str(path.relative_to(source)), recursive=False)
                else:
                    retained.append(name)
            dirs[:] = retained
            for name in sorted(names):
                path = Path(base, name)
                if path.suffix == '.pyc':
                    continue
                relative = str(path.relative_to(source))
                if path.is_symlink():
                    links[relative] = os.readlink(path)
                    output.add(path, arcname=source.name+'/'+relative, recursive=False)
                else:
                    data = path.read_bytes()
                    hashes[relative] = hashlib.sha256(data).hexdigest()
                    info = output.gettarinfo(str(path), arcname=source.name+'/'+relative)
                    info.size = len(data)
                    output.addfile(info, io.BytesIO(data))
    archive.chmod(0o600)
    with tarfile.open(archive) as saved:
        for relative, expected in hashes.items():
            assert hashlib.sha256(saved.extractfile(source.name+'/'+relative).read()).hexdigest() == expected, relative
    manifest = {'source': str(source), 'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
        'regular_file_count': len(hashes), 'files': hashes, 'symlinks': links,
        'excluded_regenerable_assets': sorted(EXCLUDED), 'paid_request_caches_included': True,
        'verification': 'All regular archive member hashes verified after writing; original untouched.'}
    path = archive.with_suffix('.manifest.json')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    path.chmod(0o600)
    print('Backup verified:', archive, 'files=', len(hashes), 'sha256=', manifest['archive_sha256'])
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    backup(args.source, args.archive)
