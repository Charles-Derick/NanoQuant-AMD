"""Verify pinned local WikiText Parquet inputs and reproduce the V2 text."""
import argparse
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq


PARQUET_SHA256 = {
    'train': '49280f3dd993cbdfd322186194133d5d1935f81e1c91064c239f2a70ebb02701',
    'test': '3ee89cd6a2ab912afd5d01e98867b46a67d9ec7a9eca0910e5e4c3cdd4cc1925',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    for split, expected in PARQUET_SHA256.items():
        path = args.directory / f'{split}.parquet'
        if not path.is_file() or path.stat().st_size > 8 * 1024**2:
            parser.error(f'Expected a local WikiText Parquet file of at most 8 MiB: {path}')
        if sha256(path.read_bytes()).hexdigest() != expected:
            parser.error(f'Incorrect pinned Parquet digest: {path}')
        rows = pq.read_table(path, columns=['text']).column('text')
        if split == 'train':
            rows = rows.slice(0, 300)
        output = args.directory / f'{split}.txt'
        output.write_bytes('\n'.join(rows.to_pylist()).encode('utf-8'))
        print(f'{sha256(output.read_bytes()).hexdigest()}  {output}')


if __name__ == '__main__':
    main()
