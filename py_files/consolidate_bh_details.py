#!/usr/bin/env python
"""
consolidate_bh_details.py
=========================

Merge a BRAHMA run's raw `blackhole_details/blackhole_details_*.txt` into one
`blackhole_details.hdf5`, in exactly the schema the runs that already ship that
file use, so `bh_accretion_tracks_from_brahma.py` can read either.

Three of the five repositioning runs -- SM5_LW10_TNG, SM5_LW10_LOWSPIN_TNG and
SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5 -- have only the 1024 text files, so
without this step they get no accretion tracks at all.

Text layout
-----------
Each line is six whitespace-separated fields:

    BH=<ParticleID>  ScaleFactor  BH_Mass  BH_Mdot  Rho  cs

Confirmed against SM5_TNG, which ships both forms: for sampled text rows, all
five numeric columns match the corresponding `blackhole_details.hdf5` entry to
within 1e-6 relative.  The ID carries a `BH=` prefix with no separating space,
which is why the files cannot be read with a plain `np.loadtxt`.

`BH_Mdot` here is the Bondi estimate, exactly as in the HDF5 form -- see
`bh_accretion_tracks_from_brahma` for why that is not the applied accretion rate
and how the applied rate is recovered from `BH_Mass`.

Output
------
Datasets `BH_ID` (int64) and `ScaleFactor`, `BH_Mass`, `BH_Mdot`, `Rho`, `cs`
(float64), each of length Nrows, written in the order the text files are read
(file index, then line order).  That matches the shipped files, which are also
unsorted; every consumer in this project sorts by (BH_ID, ScaleFactor) itself.

The simulation directories are owned by another user and are not writable, so
the output goes wherever `--out` says.  Keep it off /home: these files run to
several GB and the home quota is 40 GB.

Usage
-----
    python consolidate_bh_details.py <basePath> --out <path/to/blackhole_details.hdf5>

    python consolidate_bh_details.py \
        /orange/lblecha/.../AREPO/SM5_LW10_TNG \
        --out /blue/lblecha/pranavsatheesh/brahma_details/SM5_LW10_TNG/blackhole_details.hdf5
"""

import argparse
import datetime
import glob
import os

import h5py
import numpy as np

COLUMN_NAMES = ['ScaleFactor', 'BH_Mass', 'BH_Mdot', 'Rho', 'cs']
N_FIELDS = 1 + len(COLUMN_NAMES)

# rows buffered before each flush to the output datasets
FLUSH_ROWS = 4_000_000


def detail_text_files(base_path):
    """Sorted `blackhole_details_*.txt` of one run, in numeric file order."""
    pattern = os.path.join(base_path, 'blackhole_details', 'blackhole_details_*.txt')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"no detail text files matching {pattern}")
    return sorted(files,
                  key=lambda filename: int(filename.split('_')[-1].split('.')[0]))


def parse_detail_text(text):
    """Parse one detail file's whole contents into (bh_id, columns, n_skipped).

    `values` is (N, 5) float64 in COLUMN_NAMES order.

    Dropping the `BH=` prefix turns the file into a plain stream of numbers, which
    numpy can parse in C at ~100 MB/s.  That matters: these runs have 40-100
    million detail lines each, and a per-line Python loop takes hours where this
    takes a minute.  BH ParticleIDs are ~1e11, well inside float64's exact-integer
    range (2^53), so going through float64 and back to int64 is lossless.

    If the fast path does not yield a whole number of 6-field rows the file is
    reparsed line by line, so a truncated final line (a run killed mid-write)
    costs one slow file rather than the whole job.
    """
    numbers = np.fromstring(text.replace('BH=', ''), dtype=np.float64, sep=' ')
    if numbers.size and numbers.size % N_FIELDS == 0:
        rows = numbers.reshape(-1, N_FIELDS)
        return rows[:, 0].astype(np.int64), rows[:, 1:], 0

    bh_id_rows, value_rows, n_skipped = [], [], 0
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != N_FIELDS or not fields[0].startswith('BH='):
            n_skipped += 1
            continue
        try:
            bh_id_rows.append(int(fields[0][3:]))
            value_rows.append([float(field) for field in fields[1:]])
        except ValueError:
            n_skipped += 1
    if not bh_id_rows:
        return (np.empty(0, dtype=np.int64),
                np.empty((0, len(COLUMN_NAMES))), n_skipped)
    return (np.array(bh_id_rows, dtype=np.int64),
            np.array(value_rows, dtype=np.float64), n_skipped)


def consolidate_bh_details(base_path, outpath, overwrite=False):
    """Write one run's detail text files into a single HDF5 file."""
    base_path = os.path.join(base_path, '')
    sim_name = os.path.basename(os.path.normpath(base_path))
    text_files = detail_text_files(base_path)

    if os.path.exists(outpath) and not overwrite:
        print(f"  {outpath} already exists; pass --overwrite to rebuild it")
        return outpath
    os.makedirs(os.path.dirname(os.path.abspath(outpath)), exist_ok=True)

    total_bytes = sum(os.path.getsize(filename) for filename in text_files)
    print(f"\n=== consolidating BH details for {sim_name} ===")
    print(f"  {len(text_files)} text files, {total_bytes / 1e9:.2f} GB")
    print(f"  -> {outpath}")

    n_written = 0
    n_skipped_total = 0
    with h5py.File(outpath, 'w') as output:
        output.attrs['created'] = str(datetime.datetime.now())
        output.attrs['source'] = f'consolidated from {len(text_files)} ' \
                                 f'blackhole_details/*.txt'
        output.attrs['basePath'] = base_path
        output.attrs['sim_name'] = sim_name
        output.attrs['text_column_layout'] = (
            'BH=<ParticleID> ScaleFactor BH_Mass BH_Mdot Rho cs')
        output.attrs['notes'] = (
            'BH_Mdot is the BONDI estimate, as in the shipped blackhole_details.hdf5 '
            'files; it is not the accretion rate the simulation applied. Rows are in '
            'text-file order, not sorted.')

        datasets = {'BH_ID': output.create_dataset(
            'BH_ID', shape=(0,), maxshape=(None,), dtype=np.int64,
            chunks=(min(FLUSH_ROWS, 1_000_000),), compression='gzip',
            compression_opts=4, shuffle=True)}
        for name in COLUMN_NAMES:
            datasets[name] = output.create_dataset(
                name, shape=(0,), maxshape=(None,), dtype=np.float64,
                chunks=(min(FLUSH_ROWS, 1_000_000),), compression='gzip',
                compression_opts=4, shuffle=True)

        def flush(bh_id_parts, value_parts):
            nonlocal n_written
            if not bh_id_parts:
                return
            bh_id = np.concatenate(bh_id_parts)
            values = np.concatenate(value_parts)
            new_total = n_written + len(bh_id)
            for name, dataset in datasets.items():
                dataset.resize((new_total,))
            datasets['BH_ID'][n_written:new_total] = bh_id
            for index, name in enumerate(COLUMN_NAMES):
                datasets[name][n_written:new_total] = values[:, index]
            n_written = new_total

        bh_id_parts, value_parts, buffered = [], [], 0
        for file_index, filename in enumerate(text_files):
            if os.path.getsize(filename) == 0:
                continue
            with open(filename) as detail_file:
                bh_id, values, n_skipped = parse_detail_text(detail_file.read())
            n_skipped_total += n_skipped
            if len(bh_id):
                bh_id_parts.append(bh_id)
                value_parts.append(values)
                buffered += len(bh_id)
            if buffered >= FLUSH_ROWS:
                flush(bh_id_parts, value_parts)
                bh_id_parts, value_parts, buffered = [], [], 0
                print(f"    {file_index + 1}/{len(text_files)} files, "
                      f"{n_written:,} rows")
        flush(bh_id_parts, value_parts)

        output.attrs['num_rows'] = n_written
        output.attrs['num_skipped_lines'] = n_skipped_total

    if n_skipped_total:
        print(f"  WARNING: skipped {n_skipped_total:,} malformed lines")
    print(f"  wrote {n_written:,} rows, {os.path.getsize(outpath) / 1e9:.2f} GB")
    return outpath


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('basePath', help='BRAHMA run directory holding blackhole_details/')
    parser.add_argument('--out', required=True,
                        help='output blackhole_details.hdf5 path (keep it off /home)')
    parser.add_argument('--overwrite', action='store_true',
                        help='rebuild the output file if it already exists')
    args = parser.parse_args()
    consolidate_bh_details(args.basePath, args.out, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
