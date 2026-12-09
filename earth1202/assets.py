from pathlib import Path
import argparse
import hashlib
import os
import shutil
import tempfile
from .asset_hashes import ASSET_HASHES
from .settings import CONFIG, DATASETS


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def resolve(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Asset path outside model directory')
    return result


def verify(root, relative):
    path = resolve(root, relative)
    expected = ASSET_HASHES[relative]
    if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
        raise ValueError('Model asset checksum differs: ' + relative)
    return path


def required(datasets=DATASETS):
    selected = set()

    def walk(value):
        if isinstance(value, str) and value in ASSET_HASHES:
            selected.add(value)
        elif isinstance(value, dict):
            for entry in value.values():
                walk(entry)
        elif isinstance(value, (list, tuple)):
            for entry in value:
                walk(entry)

    for dataset in datasets:
        walk(CONFIG[dataset])
    return sorted(selected)


def export(source, destination, datasets=DATASETS, check=False):
    source = Path(source).resolve()
    destination = Path(destination).resolve() if destination is not None else None
    names = required(datasets)
    for name in names:
        verify(source, name)
    if check:
        return len(names)
    if destination is None:
        raise ValueError('A destination is required')
    if source == destination or destination.is_relative_to(source):
        raise ValueError('Use a model directory outside the source experiment')
    for name in names:
        origin = resolve(source, name)
        target = resolve(destination, name)
        if target.exists():
            verify(destination, name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix='.earth1202-', dir=target.parent)
        os.close(handle)
        try:
            shutil.copyfile(origin, temporary)
            expected = ASSET_HASHES[name]
            if Path(temporary).stat().st_size != expected['bytes'] or digest(temporary) != expected['sha256']:
                raise ValueError('Copy verification failed: ' + name)
            # Link publishes a complete file without overwriting a concurrent writer.
            try:
                os.link(temporary, target)
            except FileExistsError:
                verify(destination, name)
        finally:
            Path(temporary).unlink(missing_ok=True)
        verify(destination, name)
    return len(names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--dataset', choices=DATASETS, action='append')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.check and args.destination is None:
        parser.error('--destination is required unless --check is used')
    print(export(args.source_root, args.destination, args.dataset or DATASETS, args.check))


if __name__ == '__main__':
    main()
