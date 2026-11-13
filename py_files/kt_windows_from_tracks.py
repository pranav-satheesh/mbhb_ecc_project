#!/usr/bin/env python
"""
kt_windows_from_tracks.py
=========================

Cut each numerical merger's environmental history K(t) = rho / c_s^3 down to the
window that ends at the **next merger in that remnant's chain**, and record how
long that window lasts.

Why a separate step from `bh_accretion_tracks_from_brahma.py`
-------------------------------------------------------------
That script already pulls every remnant's details record and slices it per
merger, but each slice runs on to the end of the simulation, continuing straight
through later mergers of the same remnant.  The accretion model wants the
opposite: a stretch of environmental history that belongs to *this* binary
alone, before another numerical merger changes what the remnant is.  So this
step only re-indexes; it never re-reads the 3-6 GB details file.

Two window definitions are recorded, because they answer different questions:

    strict    ends at the next merger involving the remnant, whoever survives.
              This is the window in which the tracked object is unambiguously
              the binary's own remnant.
    swallow   ends only when the remnant is itself swallowed, continuing through
              mergers it survives.  Longer, and the one the accretion plan's
              "record subsequent merger times alongside K(t)" argues for, since
              K(t) stays a measurement of the same surviving BH's surroundings.

The strict window is the default product; `swallow_duration_yr` is written
alongside so the cost of the choice is visible rather than assumed.

Units
-----
`B(t)` is formed as mdot_bondi / bh_mass^2 straight from the track file's cgs
columns, which is the plan's definition and needs no code-unit conversion.  It
is checked against 4 pi G_code^2 (rho / c_s^3) x MDOT_UNIT / MASS_UNIT^2; the two
agree to float32 precision, so K(t) in code units and B(t) in cgs are the same
quantity up to the constant written as the `B_per_K` attribute.

Output
------
`kt-windows_brahma_<run>.hdf5` stores indices into the track file's flat sample
arrays, not copies of them, so it stays a few hundred kB.  Read a merger's
history with

    start, n = kt_offset[i], kt_length[i]
    rho, cs = tracks['rho'][start:start+n], tracks['cs'][start:start+n]
    K = rho / cs**3

Usage
-----
    python kt_windows_from_tracks.py <run_name> [--data-dir Data]
"""

import argparse
import datetime
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bh_merger_file_from_brahma import load_bh_mergers   # noqa: E402

MSUN = 1.988409870698051e33
PC = 3.085678e18
NEWTON_G = 6.6738e-8
G_CODE = 43007.1

CUT_NEXT_MERGER = 0
CUT_END_OF_RECORD = 1
CUT_NO_SAMPLES = 2
CUT_NAMES = {CUT_NEXT_MERGER: 'next merger in the chain',
             CUT_END_OF_RECORD: 'end of the details record',
             CUT_NO_SAMPLES: 'no samples in the window'}


def next_merger_scalefactor(remnant_id, a_merge, raw_a, raw_id1, raw_id2):
    """Scale factor of the next merger involving each remnant, inf if there is none.

    Also returns the next merger that *swallows* the remnant (it appears as the
    non-surviving ``BH_ID2``), which bounds the looser window, and how many later
    mergers the remnant takes part in at all.
    """
    a_next = np.full(len(remnant_id), np.inf)
    a_swallow = np.full(len(remnant_id), np.inf)
    n_later = np.zeros(len(remnant_id), dtype=np.int64)
    order = np.argsort(raw_a)
    raw_a, raw_id1, raw_id2 = raw_a[order], raw_id1[order], raw_id2[order]
    by_id = {}
    for which, ids in ((1, raw_id1), (2, raw_id2)):
        for pos, bh in enumerate(ids):
            by_id.setdefault(int(bh), []).append((raw_a[pos], which))
    for i, (bh, a0) in enumerate(zip(remnant_id, a_merge)):
        events = by_id.get(int(bh))
        if not events:
            continue
        later = [(a, w) for a, w in events if a > a0 + 1e-8]
        n_later[i] = len(later)
        if later:
            a_next[i] = min(a for a, _ in later)
            swallowed = [a for a, w in later if w == 2]
            if swallowed:
                a_swallow[i] = min(swallowed)
    return a_next, a_swallow, n_later


def build_kt_windows(run_name, data_dir='Data', base_root=None):
    track_path = os.path.join(data_dir, f'bh-accretion-tracks_brahma_{run_name}.hdf5')
    merger_path = os.path.join(data_dir, f'bh-mergers_brahma_{run_name}_holodeck.hdf5')
    for path in (track_path, merger_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    with h5py.File(track_path, 'r') as tf:
        base_path = tf.attrs['basePath']
        hubble = float(tf.attrs['HubbleParam'])
        remnant_id = tf['BH_ID_remnant'][:]
        merger_time_yr = tf['merger_time_yr'][:]
        track_offset = tf['track_offset'][:]
        track_length = tf['track_length'][:]
        sample_a = tf['scalefactor'][:]
        sample_t = tf['time_yr'][:]
        rho = tf['rho'][:]
        cs = tf['cs'][:]
        mdot_bondi = tf['mdot_bondi'][:]
        bh_mass = tf['bh_mass'][:]
    if base_root is not None:
        base_path = os.path.join(base_root, run_name)

    # Some runs have no blackhole_mergers.hdf5, and SM5_DFD_3_TNG's is stale; the
    # loader falls back to (and prefers) the raw text files in those cases.
    raw_mergers = load_bh_mergers(base_path)
    raw_a = raw_mergers['ScaleFactor']
    raw_id1, raw_id2 = raw_mergers['BH_ID1'], raw_mergers['BH_ID2']
    with h5py.File(merger_path, 'r') as mf:
        a_merge = mf['scalefactor_merger'][:]

    n_mergers = len(remnant_id)
    a_next, a_swallow, n_later = next_merger_scalefactor(
        remnant_id, a_merge, raw_a, raw_id1, raw_id2)

    # --- B(t) in cgs, and the constant linking it to code-unit K ---
    with np.errstate(divide='ignore', invalid='ignore'):
        B_cgs = mdot_bondi.astype(np.float64) / bh_mass**2
        K_code = rho.astype(np.float64) / cs.astype(np.float64)**3
    finite = np.isfinite(B_cgs) & np.isfinite(K_code) & (K_code > 0)
    B_per_K = float(np.median(B_cgs[finite] / K_code[finite]))
    spread = float(np.std(B_cgs[finite] / K_code[finite]) / B_per_K)
    mass_unit = 1e10 * MSUN / hubble
    time_unit = (1e3 * PC / hubble) / 1e5
    B_per_K_expected = 4 * np.pi * G_CODE**2 * (mass_unit / time_unit) / mass_unit**2

    kt_offset = np.zeros(n_mergers, dtype=np.int64)
    kt_length = np.zeros(n_mergers, dtype=np.int64)
    cut_reason = np.full(n_mergers, CUT_NO_SAMPLES, dtype=np.uint8)
    duration_yr = np.zeros(n_mergers)
    swallow_duration_yr = np.zeros(n_mergers)
    first_dt_yr = np.full(n_mergers, np.inf)
    max_gap_yr = np.full(n_mergers, np.inf)

    for i in range(n_mergers):
        n_track = track_length[i]
        if n_track == 0:
            continue
        start = track_offset[i]
        a_slice = sample_a[start:start + n_track]
        stop_strict = int(np.searchsorted(a_slice, a_next[i], side='left'))
        stop_swallow = int(np.searchsorted(a_slice, a_swallow[i], side='left'))
        if stop_swallow > 0:
            swallow_duration_yr[i] = (sample_t[start + stop_swallow - 1]
                                      - merger_time_yr[i])
        if stop_strict <= 0:
            continue
        kt_offset[i] = start
        kt_length[i] = stop_strict
        times = sample_t[start:start + stop_strict]
        duration_yr[i] = times[-1] - merger_time_yr[i]
        first_dt_yr[i] = times[0] - merger_time_yr[i]
        if stop_strict > 1:
            max_gap_yr[i] = np.diff(times).max()
        cut_reason[i] = (CUT_NEXT_MERGER if np.isfinite(a_next[i])
                         else CUT_END_OF_RECORD)

    out_path = os.path.join(data_dir, f'kt-windows_brahma_{run_name}.hdf5')
    with h5py.File(out_path, 'w') as out:
        out.attrs['created'] = str(datetime.datetime.now())
        out.attrs['sim_name'] = run_name
        out.attrs['track_file'] = os.path.basename(track_path)
        out.attrs['merger_file'] = os.path.basename(merger_path)
        out.attrs['HubbleParam'] = hubble
        out.attrs['B_per_K'] = B_per_K
        out.attrs['B_per_K_expected'] = B_per_K_expected
        out.attrs['B_per_K_rel_spread'] = spread
        out.attrs['window'] = ('strict: ends at the next merger involving the '
                               'remnant, whoever survives')
        out.attrs['cut_reason_codes'] = '; '.join(f'{k} = {v}'
                                                  for k, v in sorted(CUT_NAMES.items()))
        out.attrs['notes'] = (
            'kt_offset/kt_length index the FLAT sample arrays of the track file; '
            'K(t) = rho/cs**3 in code units, B(t) = mdot_bondi/bh_mass**2 in cgs, '
            'and B = B_per_K * K. mdot_bondi is the Bondi estimate, not the rate '
            'BRAHMA applied.')
        for name, data, units in [
                ('kt_offset', kt_offset, 'index into the track file sample arrays'),
                ('kt_length', kt_length, 'samples in this window; 0 = unusable'),
                ('cut_reason', cut_reason, 'see cut_reason_codes'),
                ('duration_yr', duration_yr, '[yr] strict window length'),
                ('swallow_duration_yr', swallow_duration_yr,
                 '[yr] window if continued through survived mergers'),
                ('first_sample_dt_yr', first_dt_yr, '[yr] merger to first sample'),
                ('max_gap_yr', max_gap_yr, '[yr] largest gap inside the window'),
                ('n_later_mergers', n_later, 'later mergers involving this remnant'),
                ('a_merge', a_merge, 'scale factor of this merger'),
                ('a_next', a_next, 'scale factor of the next merger in the chain'),
                ('BH_ID_remnant', remnant_id, 'BH ParticleID')]:
            out.create_dataset(name, data=data, compression='gzip', compression_opts=4)
            out[name].attrs['units'] = units

    usable = kt_length > 0
    print(f'=== K(t) windows for {run_name} ===')
    print(f'  B = {B_per_K:.6e} x K   (expected {B_per_K_expected:.6e}, '
          f'rel spread {spread:.2e})')
    print(f'  mergers with a usable window : {usable.sum()} / {n_mergers} '
          f'({100*usable.mean():.1f}%)')
    for code, name in sorted(CUT_NAMES.items()):
        print(f'    {int((cut_reason == code).sum()):6d}  {name}')
    d = duration_yr[usable] / 1e6
    print(f'  strict window [Myr]  : median {np.median(d):.1f}, '
          f'10th {np.percentile(d, 10):.2f}, 90th {np.percentile(d, 90):.0f}, '
          f'max {d.max():.0f}')
    s = swallow_duration_yr[usable] / 1e6
    print(f'  swallow window [Myr] : median {np.median(s):.1f}, '
          f'90th {np.percentile(s, 90):.0f}')
    print(f'  samples per window   : median {int(np.median(kt_length[usable]))}')
    multi = kt_length >= 2
    print(f'  single-sample windows: {int((usable & ~multi).sum())}')
    print(f'  largest gap [Myr]    : median {np.median(max_gap_yr[multi])/1e6:.3f}, '
          f'99th {np.percentile(max_gap_yr[multi], 99)/1e6:.3f}, '
          f'max {max_gap_yr[multi].max()/1e6:.3f}')
    print(f'  Saved {out_path}')
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_name')
    parser.add_argument('--data-dir', default='Data')
    parser.add_argument('--base-root', default=None,
                        help='override the run directory root recorded in the track file')
    args = parser.parse_args()
    build_kt_windows(args.run_name, data_dir=args.data_dir, base_root=args.base_root)


if __name__ == '__main__':
    main()
