#!/usr/bin/env python3
"""Unpack the data archive `oceandata_required.zip` into the data root `$OCEANDATA`.

Usage: `python scripts/unpack_data.py <path to oceandata_required.zip> [--dest DIR] [--keep-inner]`.

The archive holds the reference grids and the trained model as plain files, and every sampling run as a nested zip
`<folder>/<run>.zip` whose entries are `<run>/<timestamp>/...`, relative to `<folder>`. The script extracts the
archive into `--dest` (default `$OCEANDATA`), then extracts every nested zip into the folder that holds it and deletes
it (kept with `--keep-inner`), which gives the layout the code expects
(`models/dino-fusion/tav0h83b/inference/<prefix>/<run>/<timestamp>/`). Re-running it is harmless: existing files are
overwritten with the same content. Only the standard library is used.
"""
import argparse
import os
import sys
import zipfile
from pathlib import Path


def safe_extract(archive, dest):
    """Extract every entry of the open ZipFile `archive` under `dest`, refusing entries that would land outside it.
    Returns the paths of the extracted files."""
    dest = dest.resolve()
    written = []
    for info in archive.infolist():
        target = (dest / info.filename).resolve()
        if dest != target and dest not in target.parents:
            sys.exit(f'Refusing entry outside the destination: {info.filename}')
        archive.extract(info, dest)
        if not info.is_dir():
            written.append(target)
    return written


def main():
    """Extract the outer archive, then each nested run zip in place."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('archive', type=Path, help='path to oceandata_required.zip')
    parser.add_argument('--dest', type=Path, default=os.environ.get('OCEANDATA'),
                        help='data root to extract into (default: $OCEANDATA)')
    parser.add_argument('--keep-inner', action='store_true', help='keep the nested run zips after extracting them')
    args = parser.parse_args()
    if args.dest is None:
        sys.exit('Set OCEANDATA or pass --dest')
    args.dest.mkdir(parents=True, exist_ok=True)

    print(f'Extracting {args.archive} into {args.dest}')
    with zipfile.ZipFile(args.archive) as archive:
        written = safe_extract(archive, args.dest)

    inner = sorted(p for p in written if p.suffix == '.zip')
    for i, path in enumerate(inner, 1):
        print(f'[{i}/{len(inner)}] {path.relative_to(args.dest.resolve())}')
        with zipfile.ZipFile(path) as archive:
            safe_extract(archive, path.parent)
        if not args.keep_inner:
            path.unlink()
    print(f'Done: {len(written) - len(inner)} files and {len(inner)} run archives extracted into {args.dest}')


if __name__ == '__main__':
    main()
