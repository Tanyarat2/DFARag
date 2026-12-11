"""Mount immutable HippoRAG index data with private writable metadata/lock paths."""
from pathlib import Path
import shutil


def mount_private_source(root, previous, domains):
    root, previous = Path(root), Path(previous)
    proxy = root / 'hippo-source'
    proxy.mkdir(parents=True, exist_ok=True)
    vendor = proxy / 'vendor'
    if not vendor.exists():
        vendor.symlink_to(previous / 'vendor', target_is_directory=True)
    if vendor.resolve() != (previous / 'vendor').resolve():
        raise ValueError('Unexpected private HippoRAG vendor mount')
    for domain in domains:
        originals = [p for p in (previous / 'hipporag-runtime' / domain).iterdir()
                     if p.is_dir() and (p / 'ready').is_file()]
        if len(originals) != 1:
            raise ValueError(f'Expected one original HippoRAG snapshot for {domain}')
        original = originals[0]
        local = proxy / 'hipporag-runtime' / domain / original.name
        local.mkdir(parents=True, exist_ok=True)
        for source in original.rglob('*'):
            relative = source.relative_to(original)
            target = local / relative
            if source.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif source.name.endswith(('.lock', '.tmp')):
                continue
            elif source.name == 'index_manifest.json':
                if target.exists():
                    if target.read_bytes() != source.read_bytes():
                        raise ValueError('Private HippoRAG manifest differs from original')
                else:
                    # A new writable file; never inherit the other user's lock inode/mode.
                    shutil.copyfile(source, target)
            else:
                if not target.exists():
                    target.symlink_to(source.resolve())
                if not target.is_symlink() or target.resolve() != source.resolve():
                    raise ValueError(f'Unexpected private HippoRAG data mount: {target}')
        # Repair only the old, known snapshot symlink from the previous worker.
        active = root / 'hippo-runtime' / domain / original.name
        if active.is_symlink():
            if active.resolve() == original.resolve():
                active.unlink()
            elif active.resolve() != local.resolve():
                raise ValueError('Unexpected active HippoRAG snapshot mount')
    return proxy
