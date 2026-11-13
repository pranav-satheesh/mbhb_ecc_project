#!/usr/bin/env python
"""
bh_accretion_tracks_from_brahma.py
==================================

Build the post-merger BH accretion time series ("tracks") that go with a
`bh-mergers_brahma_<run>_holodeck.hdf5` file written by
`bh_merger_file_from_brahma.py`.

For every merger in that file, the remnant BH -- the BH left standing at the end
of the merger chain, i.e. the `BH_ID_remnant` the merger file already records --
is followed forward in time through `blackhole_details.hdf5` from the moment of
the merger.  That record samples the BH every ~1.3 Myr (median; down to ~0.7 Myr
for the most active tenth), which is roughly a thousand times finer than the
~33 snapshots the merger file itself is built from.

Details writes `ScaleFactor` with only ~6 decimals, so the finest time it can
express is 0.007 Myr at z = 15 and 0.016 Myr at z = 1 -- well below the actual
sampling, except for the 2.4% of rows whose timestep was short enough that
several landed on one scale factor.  Those groups are collapsed to their last
entry before anything is differenced; see `load_details_for_bhs`.

Why both an "applied" and a "Bondi" accretion rate
--------------------------------------------------
The details file's own `BH_Mdot` column is the *Bondi* estimate, NOT the rate
BRAHMA actually applied.  Measured on SM5_TNG at z = 0:

    details BH_Mdot  vs  snapshot BH_MdotBondi : median 0.000 dex, 100% within
                                                 0.01 dex  -> they are the same
    details BH_Mdot  vs  snapshot BH_Mdot      : median +3.16 dex

so taking the details column at face value overstates the accretion rate by
~3 dex in the median.  The Eddington limit does not explain the gap either --
Bondi never exceeds Eddington in these runs, so `min(Bondi, Eddington)` does not
recover the applied rate.

The applied rate *is* recoverable, because details also stores `BH_Mass`, which
grows by exactly the accretion BRAHMA applied.  Differencing it reproduces the
snapshot `BH_CumMassGrowth_QM + BH_CumMassGrowth_RM` accreted mass over
snapshots 30 -> 32 of SM5_TNG to a median of +0.0001 dex (71% of BHs within 0.01
dex, 91% within 0.1 dex).  So this script writes

    mdot_applied   dM/dt from the details `BH_Mass` column  <- the real accretion
    mdot_bondi     the details `BH_Mdot` column as stored    <- Bondi estimate

and `lambda_edd` is built from `mdot_applied`.  Use `mdot_bondi` for how fast
the *gas supply* fluctuates, never as the accretion rate.

Mergers interrupt the mass record
---------------------------------
A remnant that swallows another BH later gains its mass discontinuously, which a
naive dM/dt would read as a huge accretion spike.  Every merger in
`blackhole_mergers.hdf5` where this BH is the survivor (`BH_ID1`) therefore has
its swallowed mass (`BH_Mass2`) subtracted from the interval it falls in, and the
affected sample is flagged `SAMPLE_MERGER_CORRECTED`.  Intervals that still come
out negative are clipped to zero and flagged `SAMPLE_MASS_DECREASED`.

Storage layout: one block per remnant BH, not one per merger
------------------------------------------------------------
29483 mergers in SM5_TNG share only 11177 distinct remnant BHs, because every
merger in one chain has the same remnant and a BH can host several mergers over
its life.  Writing a separate copy of the track for each merger would cost 6.8 GB
for a 1 Gyr window; storing each BH's record once and pointing the mergers into
it costs 0.94 GB for the same window, and 1.36 GB for the whole remaining history
of every remnant.  So the samples live in flat, concatenated arrays and each
merger carries an (offset, length) into them:

    block_bh_id[b], block_offset[b], block_length[b]   one block per remnant BH
    track_offset[i], track_length[i]                   merger i's slice
    track_block[i]                                     which block it is in

Merger i's own samples are therefore

    start = track_offset[i]
    mdot  = mdot_applied[start : start + track_length[i]]

and `track_length[i] == 0` marks a merger with no usable track (its remnant is
absent from the details file, or the window holds no samples).  Rows are aligned
with the merger file one-for-one, so `track_offset[i]` belongs to the same merger
as that file's `BH_ID_remnant[i]`.

Only 4 of the 7 usable BRAHMA runs ship a consolidated
`blackhole_details.hdf5` -- SM5_TNG, SM5_DFD_3_TNG, SM5_LW10_DFD_3_TNG and
SM5_LW10_LOWSPIN_RICH_TNG.  SM5_LW10_TNG, SM5_LW10_LOWSPIN_TNG and
SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5 have only the raw
`blackhole_details/*.txt`; this script reports them as skipped rather than
guessing at the text layout.

Usage
-----
    python bh_accretion_tracks_from_brahma.py <basePath> <mergerFile> [options]

    python bh_accretion_tracks_from_brahma.py \
        /orange/lblecha/.../AREPO/SM5_TNG \
        Data/bh-mergers_brahma_SM5_TNG_holodeck.hdf5

Needs more memory than the merger-file step: the details file is 3-6 GB and the
filtered columns are held in RAM, so allow ~16 GB.
"""

import argparse
import datetime
import os

import h5py
import numpy as np

from bh_merger_file_from_brahma import load_bh_mergers

# --- CGS constants (same values as bh_merger_file_from_brahma) ---
MSUN = 1.988409870698051e33   # [g]
YR = 3.15576e7                # [s]

# AREPO mass/time code units: 1e10 Msun/h and 0.978 Gyr/h -> the h cancels in Mdot
MDOT_CODE_TO_MSUN_PER_YR = 1.0e10 / 0.978e9   # = 10.2249

# BH_MdotEddington / BH_Mass in code units, as measured in lambda_time_average.py
# (identical at every snapshot to 1 part in 1e5; radiative efficiency 0.2).
EDDINGTON_RATE_PER_UNIT_MASS = 16.02677

# Cosmology integration, matching lambda_time_average._build_scale_factor_to_time_table
SECONDS_PER_YEAR = 3.155693e7
MPC_IN_KM = 3.0856775814913673e19

DETAILS_FIELDS = ['BH_ID', 'ScaleFactor', 'BH_Mass', 'BH_Mdot', 'Rho', 'cs']

# --- per-sample flags, written as `sample_flags` ---
SAMPLE_MERGER_CORRECTED = 1   # a swallowed BH's mass was subtracted here
SAMPLE_MASS_DECREASED = 2     # dM < 0 even after correction; mdot clipped to 0
SAMPLE_BLOCK_END = 4          # last sample of its BH's block, so dM/dt is unknown

# --- why each merger's track stops, written as `track_end_reason` ---
END_NO_TRACK = 0          # remnant absent from the details file entirely
END_SIMULATION = 1        # ran to the end of the BH's details record
END_WINDOW = 2            # truncated by --window-gyr
END_SWALLOWED = 3         # the remnant was itself swallowed by a later merger
END_NAMES = {END_NO_TRACK: 'no details record for the remnant',
             END_SIMULATION: 'end of the details record',
             END_WINDOW: 'truncated at the requested window',
             END_SWALLOWED: 'remnant swallowed by a later merger'}


# -----------------------------------------------------------------------------
# Cosmology
# -----------------------------------------------------------------------------

def scale_factor_to_time_table(hubble_param, omega_matter, n_points=8000):
    """Return (scale_factor_grid, cosmic_time_yr_grid) for interpolation.

    Flat LCDM, matter + lambda only; radiation is irrelevant over a > 0.03.
    Same construction as `lambda_time_average._build_scale_factor_to_time_table`,
    so times from the two modules are directly comparable.
    """
    hubble_now_per_year = 100.0 * hubble_param / MPC_IN_KM * SECONDS_PER_YEAR
    omega_lambda = 1.0 - omega_matter

    scale_factor_grid = np.logspace(-6.0, 0.0, n_points)
    hubble_at_a = hubble_now_per_year * np.sqrt(
        omega_matter * scale_factor_grid ** -3 + omega_lambda)
    dt_da = 1.0 / (scale_factor_grid * hubble_at_a)

    cosmic_time_yr_grid = np.concatenate(
        [[0.0], np.cumsum(0.5 * (dt_da[1:] + dt_da[:-1]) * np.diff(scale_factor_grid))])
    return scale_factor_grid, cosmic_time_yr_grid


# -----------------------------------------------------------------------------
# Inputs
# -----------------------------------------------------------------------------

def load_merger_targets(merger_file_path):
    """Remnant BH and merger time of every merger in a BH-merger file.

    Returns a dict with `remnant_bh_id`, `merger_scale_factor`, the cosmology
    attributes needed to put those on a cosmic-time axis, and `sim_name`.
    """
    with h5py.File(merger_file_path, 'r') as merger_file:
        for required in ('BH_ID_remnant', 'scalefactor_merger'):
            if required not in merger_file:
                raise KeyError(
                    f"{merger_file_path} has no '{required}' dataset; it was not "
                    f"written by bh_merger_file_from_brahma.py")
        return {
            'remnant_bh_id': merger_file['BH_ID_remnant'][:].astype(np.int64),
            'merger_scale_factor': merger_file['scalefactor_merger'][:].astype(float),
            'hubble_param': float(merger_file.attrs['HubbleParam']),
            'omega_matter': float(merger_file.attrs['Omega0']),
            'sim_name': str(merger_file.attrs['sim_name']),
        }


def load_swallow_events(base_path):
    """Mergers grouped by the BH that survived them.

    Returns {surviving_bh_id: (scale_factors, swallowed_masses_code)}, both arrays
    sorted by scale factor, plus the set of BH IDs that were themselves swallowed
    at some point.  The first is what lets a merger-driven mass jump be removed
    from dM/dt; the second is what distinguishes "this track ends because the BH
    was eaten" from "this track ends because the simulation ended".
    """
    # `load_bh_mergers` is used rather than reading blackhole_mergers.hdf5 here,
    # because some runs ship only the raw blackhole_mergers/*.txt (SM5_LW10_DFD_3_TNG)
    # and in others the consolidated HDF5 is stale (SM5_DFD_3_TNG stops at z~2 while
    # the text files reach z~0).  That function already prefers whichever is complete.
    mergers = load_bh_mergers(base_path)
    surviving = mergers['BH_ID1'].astype(np.int64)
    swallowed = mergers['BH_ID2'].astype(np.int64)
    swallowed_mass = mergers['BH_Mass2'].astype(float)
    scale_factor = mergers['ScaleFactor'].astype(float)

    order = np.lexsort((scale_factor, surviving))
    surviving, swallowed_mass = surviving[order], swallowed_mass[order]
    scale_factor = scale_factor[order]

    unique_survivor, block_start = np.unique(surviving, return_index=True)
    block_stop = np.append(block_start[1:], len(surviving))
    swallows_by_survivor = {
        int(bh_id): (scale_factor[start:stop], swallowed_mass[start:stop])
        for bh_id, start, stop in zip(unique_survivor, block_start, block_stop)}
    return swallows_by_survivor, set(swallowed.tolist())


def load_details_for_bhs(details_path, wanted_bh_ids, chunk_rows=8_000_000):
    """Details entries for a chosen set of BHs, as one block per BH in time order.

    The details file runs to tens of millions of rows and several GB, so it is
    read one column at a time in chunks and filtered down to `wanted_bh_ids`
    before anything is kept.  Physical columns are stored as float32 -- they carry
    ~7 significant digits, far more than the simulation's own precision -- while
    the scale factor stays float64 because it has to be differenced into a time.

    Returns (block_bh_id, block_start, block_stop, columns), where `columns` maps
    each name in DETAILS_FIELDS (except BH_ID) to its filtered array and the three
    block arrays describe the contiguous, time-sorted span of each BH.
    """
    wanted = np.asarray(sorted(int(bh_id) for bh_id in wanted_bh_ids), dtype=np.int64)

    with h5py.File(details_path, 'r') as details_file:
        n_rows = details_file['BH_ID'].shape[0]
        print(f"  details file: {n_rows:,} rows, {os.path.getsize(details_path)/1e9:.1f} GB")

        keep_chunks = []
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            chunk_ids = details_file['BH_ID'][start:stop]
            keep_chunks.append(np.isin(chunk_ids, wanted))
        keep = np.concatenate(keep_chunks)
        n_keep = int(keep.sum())
        print(f"  {n_keep:,} rows belong to the {len(wanted):,} remnant BHs "
              f"({n_keep / max(n_rows, 1):.1%})")

        columns = {}
        for name in DETAILS_FIELDS:
            dtype = np.float64 if name in ('ScaleFactor',) else (
                np.int64 if name == 'BH_ID' else np.float32)
            values = np.empty(n_keep, dtype=dtype)
            filled = 0
            for start in range(0, n_rows, chunk_rows):
                stop = min(start + chunk_rows, n_rows)
                chunk_keep = keep[start:stop]
                n_chunk = int(chunk_keep.sum())
                if n_chunk:
                    values[filled:filled + n_chunk] = \
                        details_file[name][start:stop][chunk_keep]
                    filled += n_chunk
            columns[name] = values

    bh_id = columns.pop('BH_ID')
    order = np.lexsort((columns['ScaleFactor'], bh_id))
    bh_id = bh_id[order]
    for name in list(columns):
        columns[name] = columns[name][order]

    # `ScaleFactor` is written with only ~6 decimals, so several consecutive BH
    # timesteps can land on one value -- 2.4% of rows in SM5_TNG, in groups of up
    # to 23.  Differencing straight through those gives zero-length intervals and
    # an undefined dM/dt, so each (BH, scale factor) group is collapsed to its
    # LAST entry: the most evolved state at that time.  The mass gained across the
    # group is still counted, because the preceding distinct time keeps its own
    # last entry as the interval's starting point.
    scale_factor = columns['ScaleFactor']
    is_last_at_this_time = np.ones(len(bh_id), dtype=bool)
    if len(bh_id) > 1:
        repeats = (np.diff(bh_id) == 0) & (np.diff(scale_factor) == 0)
        is_last_at_this_time[:-1] = ~repeats
        n_collapsed = int(repeats.sum())
        if n_collapsed:
            print(f"  collapsed {n_collapsed:,} rows sharing a (BH, scale factor) "
                  f"with a later one ({n_collapsed / len(bh_id):.2%})")
        bh_id = bh_id[is_last_at_this_time]
        for name in list(columns):
            columns[name] = columns[name][is_last_at_this_time]

    block_bh_id, block_start = np.unique(bh_id, return_index=True)
    block_stop = np.append(block_start[1:], len(bh_id))
    return block_bh_id, block_start, block_stop, columns


# -----------------------------------------------------------------------------
# Applied accretion rate
# -----------------------------------------------------------------------------

def applied_mdot_of_block(cosmic_time_yr, mass_code, swallow_times_yr,
                          swallowed_mass_code):
    """dM/dt in code mass per year for one BH's details block, merger-corrected.

    Sample k covers [t_k, t_{k+1}), so its rate is the mass gained over that
    interval divided by its duration.  Any BH swallowed inside the interval has
    its mass removed first, because that mass was not accreted.  The final sample
    has no following entry and is returned as NaN.
    """
    n_samples = len(cosmic_time_yr)
    mdot = np.full(n_samples, np.nan)
    flags = np.zeros(n_samples, dtype=np.uint8)
    if n_samples == 0:
        return mdot, flags
    flags[-1] |= SAMPLE_BLOCK_END
    if n_samples < 2:
        return mdot, flags

    duration = np.diff(cosmic_time_yr)
    mass_gained = np.diff(mass_code).astype(np.float64)

    if len(swallow_times_yr):
        # a swallow at t lands in the interval that starts at the last sample <= t
        interval = np.searchsorted(cosmic_time_yr, swallow_times_yr, side='right') - 1
        inside = (interval >= 0) & (interval < n_samples - 1)
        if inside.any():
            removed = np.bincount(interval[inside],
                                  weights=swallowed_mass_code[inside],
                                  minlength=n_samples - 1)
            mass_gained -= removed
            flags[:-1][removed > 0] |= SAMPLE_MERGER_CORRECTED

    decreased = mass_gained < 0
    flags[:-1][decreased] |= SAMPLE_MASS_DECREASED
    mass_gained[decreased] = 0.0

    with np.errstate(divide='ignore', invalid='ignore'):
        mdot[:-1] = np.where(duration > 0, mass_gained / duration, np.nan)
    return mdot, flags


# -----------------------------------------------------------------------------
# Track assembly
# -----------------------------------------------------------------------------

def build_accretion_tracks(base_path, merger_file_path, window_gyr=np.inf,
                           details_path=None):
    """Post-merger accretion track of the remnant BH of every merger.

    Returns a dict of flat per-sample arrays, per-block arrays and per-merger
    arrays, ready to be written out.  See the module docstring for the layout.
    """
    targets = load_merger_targets(merger_file_path)
    remnant_bh_id = targets['remnant_bh_id']
    n_mergers = len(remnant_bh_id)
    print(f"  {n_mergers:,} mergers, {len(np.unique(remnant_bh_id)):,} distinct "
          f"remnant BHs")

    scale_factor_grid, cosmic_time_grid = scale_factor_to_time_table(
        targets['hubble_param'], targets['omega_matter'])
    merger_time_yr = np.interp(targets['merger_scale_factor'],
                               scale_factor_grid, cosmic_time_grid)

    swallows_by_survivor, ever_swallowed = load_swallow_events(base_path)

    if details_path is None:
        details_path = os.path.join(base_path, 'blackhole_details.hdf5')
    block_bh_id, block_start, block_stop, columns = load_details_for_bhs(
        details_path, set(remnant_bh_id.tolist()))
    details_time_yr = np.interp(columns['ScaleFactor'],
                                scale_factor_grid, cosmic_time_grid)
    # --- per-block: applied mdot, and the sample range each block contributes ---
    hubble = targets['hubble_param']
    code_mass_to_g = 1.0e10 / hubble * MSUN
    window_yr = np.inf if not np.isfinite(window_gyr) else float(window_gyr) * 1e9

    # a block only needs the samples from its earliest merger onward
    earliest_merger_yr = {}
    latest_merger_yr = {}
    for bh_id, time_yr in zip(remnant_bh_id.tolist(), merger_time_yr.tolist()):
        if bh_id not in earliest_merger_yr or time_yr < earliest_merger_yr[bh_id]:
            earliest_merger_yr[bh_id] = time_yr
        if bh_id not in latest_merger_yr or time_yr > latest_merger_yr[bh_id]:
            latest_merger_yr[bh_id] = time_yr

    # Mdot_Eddington in code units is EDDINGTON_RATE_PER_UNIT_MASS * BH_Mass, so in
    # CGS it is that times the code-Mdot conversion.  Going through CGS keeps the
    # code time unit out of the Eddington ratio entirely.
    eddington_mdot_per_code_mass = (EDDINGTON_RATE_PER_UNIT_MASS
                                    * MDOT_CODE_TO_MSUN_PER_YR * MSUN / YR)

    collected = {name: [] for name in ('scalefactor', 'time_yr', 'mdot_applied',
                                       'mdot_bondi', 'bh_mass', 'lambda_edd',
                                       'rho', 'cs', 'sample_flags')}
    out_block_bh_id, out_block_offset, out_block_length = [], [], []
    block_cut_by_window = []
    block_of_bh = {}
    total_samples = 0

    for block, bh_id in enumerate(block_bh_id.tolist()):
        entries = slice(block_start[block], block_stop[block])
        block_time = details_time_yr[entries]
        block_mass = columns['BH_Mass'][entries]

        swallow_scale_factor, swallowed_mass = swallows_by_survivor.get(
            bh_id, (np.empty(0), np.empty(0)))
        swallow_time = (np.interp(swallow_scale_factor, scale_factor_grid,
                                  cosmic_time_grid) if len(swallow_scale_factor)
                        else np.empty(0))
        # dM/dt is differenced over the whole record, so a sample kept at the start
        # of the window still sees the entry before it
        mdot_applied, sample_flags = applied_mdot_of_block(
            block_time, block_mass, swallow_time, swallowed_mass)

        first = int(np.searchsorted(block_time, earliest_merger_yr[bh_id], side='left'))
        last = (len(block_time) if not np.isfinite(window_yr) else
                int(np.searchsorted(block_time, latest_merger_yr[bh_id] + window_yr,
                                    side='right')))
        if last <= first:
            continue

        keep = slice(entries.start + first, entries.start + last)
        mass_code = columns['BH_Mass'][keep].astype(np.float64)
        mdot_code_per_yr = mdot_applied[first:last]
        mdot_applied_cgs = mdot_code_per_yr * code_mass_to_g / YR

        with np.errstate(divide='ignore', invalid='ignore'):
            lambda_edd = np.where(
                mass_code > 0,
                mdot_applied_cgs / (eddington_mdot_per_code_mass * mass_code),
                np.nan)

        collected['scalefactor'].append(columns['ScaleFactor'][keep])
        collected['time_yr'].append(details_time_yr[keep])
        collected['mdot_applied'].append(mdot_applied_cgs.astype(np.float32))
        collected['mdot_bondi'].append(
            (columns['BH_Mdot'][keep].astype(np.float64)
             * MDOT_CODE_TO_MSUN_PER_YR * MSUN / YR).astype(np.float32))
        # float64, not float32: a mass in grams passes float32's 3.4e38 ceiling at
        # 1.7e5 Msun, which is below BRAHMA's own seed mass
        collected['bh_mass'].append(mass_code * code_mass_to_g)
        collected['lambda_edd'].append(lambda_edd.astype(np.float32))
        collected['rho'].append(columns['Rho'][keep])
        collected['cs'].append(columns['cs'][keep])
        collected['sample_flags'].append(sample_flags[first:last])

        block_of_bh[bh_id] = len(out_block_bh_id)
        out_block_bh_id.append(bh_id)
        out_block_offset.append(total_samples)
        out_block_length.append(last - first)
        block_cut_by_window.append(last < len(block_time))
        total_samples += last - first

    print(f"  {total_samples:,} samples over {len(out_block_bh_id):,} stored blocks")

    empty_dtype = {'scalefactor': np.float64, 'time_yr': np.float64,
                   'bh_mass': np.float64, 'sample_flags': np.uint8}
    samples = {
        name: (np.concatenate(parts) if parts
               else np.empty(0, dtype=empty_dtype.get(name, np.float32)))
        for name, parts in collected.items()}

    # --- per-merger slices into those arrays ---
    track_block = np.full(n_mergers, -1, dtype=np.int64)
    track_offset = np.zeros(n_mergers, dtype=np.int64)
    track_length = np.zeros(n_mergers, dtype=np.int64)
    track_end_reason = np.full(n_mergers, END_NO_TRACK, dtype=np.uint8)

    for merger in range(n_mergers):
        bh_id = int(remnant_bh_id[merger])
        out_block = block_of_bh.get(bh_id)
        if out_block is None:
            continue
        block_offset = out_block_offset[out_block]
        block_length = out_block_length[out_block]
        block_time = samples['time_yr'][block_offset:block_offset + block_length]

        start = int(np.searchsorted(block_time, merger_time_yr[merger], side='left'))
        stop = (block_length if not np.isfinite(window_yr) else
                int(np.searchsorted(block_time, merger_time_yr[merger] + window_yr,
                                    side='right')))
        if stop <= start:
            continue

        track_block[merger] = out_block
        track_offset[merger] = block_offset + start
        track_length[merger] = stop - start
        if stop < block_length or block_cut_by_window[out_block]:
            track_end_reason[merger] = END_WINDOW
        elif bh_id in ever_swallowed:
            track_end_reason[merger] = END_SWALLOWED
        else:
            track_end_reason[merger] = END_SIMULATION

    # Some runs ship a details file that stops long before z = 0 -- SM5_DFD_3_TNG
    # ends at a = 0.334 (z = 2.0) while its mergers run to z = 0.  Mergers past
    # that point can have no track at all, so report the coverage rather than
    # letting it show up only as a low resolved fraction.
    details_scale_factor_range = (float(columns['ScaleFactor'].min()),
                                  float(columns['ScaleFactor'].max()))
    n_after_details = int((targets['merger_scale_factor']
                           > details_scale_factor_range[1]).sum())

    return {
        'samples': samples,
        'details_scale_factor_range': details_scale_factor_range,
        'n_mergers_after_details_end': n_after_details,
        'block_bh_id': np.array(out_block_bh_id, dtype=np.int64),
        'block_offset': np.array(out_block_offset, dtype=np.int64),
        'block_length': np.array(out_block_length, dtype=np.int64),
        'track_block': track_block,
        'track_offset': track_offset,
        'track_length': track_length,
        'track_end_reason': track_end_reason,
        'merger_time_yr': merger_time_yr,
        'remnant_bh_id': remnant_bh_id,
        'targets': targets,
        'window_gyr': window_gyr,
    }


def write_accretion_tracks_file(tracks, outpath, base_path, merger_file_path):
    """Write the track file described in the module docstring."""
    samples = tracks['samples']
    targets = tracks['targets']
    n_mergers = len(tracks['track_length'])
    has_track = tracks['track_length'] > 0

    with h5py.File(outpath, 'w') as output:
        output.attrs['created'] = str(datetime.datetime.now())
        output.attrs['source'] = ('BRAHMA blackhole_details.hdf5 + '
                                  'blackhole_mergers.hdf5')
        output.attrs['sim_name'] = targets['sim_name']
        output.attrs['basePath'] = base_path
        output.attrs['merger_file'] = os.path.basename(merger_file_path)
        output.attrs['HubbleParam'] = targets['hubble_param']
        output.attrs['Omega0'] = targets['omega_matter']
        output.attrs['num_mergers'] = n_mergers
        output.attrs['num_mergers_with_track'] = int(has_track.sum())
        output.attrs['num_samples'] = len(samples['time_yr'])
        output.attrs['num_blocks'] = len(tracks['block_bh_id'])
        output.attrs['window_gyr'] = (str(tracks['window_gyr'])
                                      if not np.isfinite(tracks['window_gyr'])
                                      else float(tracks['window_gyr']))
        output.attrs['tracked_bh'] = ('remnant (BH_ID_remnant), forward in time '
                                      'from the merger')
        output.attrs['notes'] = (
            'mdot_applied is dM/dt from the details BH_Mass column, with the mass '
            'of any BH swallowed in an interval removed; it is the accretion rate '
            'BRAHMA actually applied. mdot_bondi is the details BH_Mdot column, '
            'which is the Bondi estimate and sits ~3 dex above the applied rate -- '
            'do not read it as the accretion rate. lambda_edd is built from '
            'mdot_applied. Rows align with the merger file one-for-one.')
        output.attrs['track_end_reason_codes'] = '; '.join(
            f'{code} = {name}' for code, name in sorted(END_NAMES.items()))
        output.attrs['sample_flag_bits'] = (
            f'{SAMPLE_MERGER_CORRECTED} = swallowed-BH mass subtracted here; '
            f'{SAMPLE_MASS_DECREASED} = dM < 0 after correction, mdot clipped to 0; '
            f'{SAMPLE_BLOCK_END} = last sample of its block, mdot_applied is NaN')

        def write(name, data, shape, units):
            output.create_dataset(name, data=data, compression='gzip',
                                  compression_opts=4, shuffle=True)
            output[name].attrs['dataShape'] = shape
            output[name].attrs['units'] = units

        # --- per-sample, flat and shared between mergers ---
        write('scalefactor', samples['scalefactor'], 'Nsamples', 'scale factor []')
        write('time_yr', samples['time_yr'], 'Nsamples', '[yr] cosmic time')
        write('mdot_applied', samples['mdot_applied'], 'Nsamples',
              '[g/s] dM/dt from details BH_Mass, merger jumps removed -- the '
              'accretion rate BRAHMA applied')
        write('mdot_bondi', samples['mdot_bondi'], 'Nsamples',
              '[g/s] details BH_Mdot = the BONDI estimate, ~3 dex above the '
              'applied rate; not the accretion rate')
        write('bh_mass', samples['bh_mass'], 'Nsamples', '[g]')
        write('lambda_edd', samples['lambda_edd'], 'Nsamples',
              'mdot_applied / Mdot_Eddington(M), dimensionless')
        write('rho', samples['rho'], 'Nsamples',
              'AREPO code density, as stored in details/Rho (not converted)')
        write('cs', samples['cs'], 'Nsamples',
              'AREPO code sound speed, as stored in details/cs (not converted)')
        write('sample_flags', samples['sample_flags'], 'Nsamples',
              'bit flags; see the sample_flag_bits attribute')

        # --- per stored block, one per remnant BH ---
        write('block_bh_id', tracks['block_bh_id'], 'Nblocks', 'BH ParticleID')
        write('block_offset', tracks['block_offset'], 'Nblocks',
              'start index of this block in the per-sample arrays')
        write('block_length', tracks['block_length'], 'Nblocks', 'samples in block')

        # --- per merger, aligned with the merger file ---
        write('track_block', tracks['track_block'], 'Nmrg',
              'index into block_* for this merger, -1 if it has no track')
        write('track_offset', tracks['track_offset'], 'Nmrg',
              'start index of this merger track in the per-sample arrays')
        write('track_length', tracks['track_length'], 'Nmrg',
              'samples in this merger track; 0 = no usable track')
        write('track_end_reason', tracks['track_end_reason'], 'Nmrg',
              'why the track stops; see the track_end_reason_codes attribute')
        write('merger_time_yr', tracks['merger_time_yr'], 'Nmrg',
              '[yr] cosmic time of the merger, the zero point of its track')
        write('BH_ID_remnant', tracks['remnant_bh_id'], 'Nmrg',
              'BH ParticleID followed for this merger')

    print(f"Saved {outpath}")
    return outpath


def build_accretion_tracks_file(base_path, merger_file_path, save_path=None,
                                outname=None, window_gyr=np.inf,
                                details_path=None):
    """Build and write the accretion-track companion of one merger file."""
    base_path = os.path.join(base_path, '')
    sim_name = os.path.basename(os.path.normpath(base_path))

    if details_path is None:
        details_path = os.path.join(base_path, 'blackhole_details.hdf5')
    if not os.path.exists(details_path):
        print(f"\n=== {sim_name}: SKIPPED ===")
        print(f"  no BH details file at {details_path}")
        print(f"  this run ships only the raw blackhole_details/*.txt; run "
              f"consolidate_bh_details.py and pass the result with --details-file")
        return None

    if save_path is None:
        save_path = os.path.dirname(os.path.abspath(merger_file_path))
    if outname is None:
        outname = f"bh-accretion-tracks_brahma_{sim_name}.hdf5"
    outpath = os.path.join(save_path, outname)

    window_label = 'to end of simulation' if not np.isfinite(window_gyr) \
        else f'{window_gyr:g} Gyr after the merger'
    print(f"\n=== BH accretion tracks for {sim_name} ===")
    print(f"  merger file : {merger_file_path}")
    print(f"  details     : {details_path}")
    print(f"  window      : {window_label}")

    tracks = build_accretion_tracks(base_path, merger_file_path,
                                    window_gyr=window_gyr,
                                    details_path=details_path)

    length = tracks['track_length']
    reason = tracks['track_end_reason']
    details_low, details_high = tracks['details_scale_factor_range']
    print(f"\n  details cover a = {details_low:.4f} -> {details_high:.4f}  "
          f"(z = {1.0 / details_high - 1.0:.2f} -> {1.0 / details_low - 1.0:.2f})")
    if details_high < 0.99:
        print(f"  WARNING: the details record stops at z = "
              f"{1.0 / details_high - 1.0:.2f}, well before z = 0, so it is "
              f"truncated rather than complete")
        print(f"           {tracks['n_mergers_after_details_end']:,} mergers happen "
              f"after it ends and get no track at all")
    print(f"\n  mergers with a track : {int((length > 0).sum()):,} / {len(length):,} "
          f"({(length > 0).mean():.1%})")
    if (length > 0).any():
        print(f"  samples per track    : median {int(np.median(length[length > 0])):,}  "
              f"max {int(length.max()):,}")
    for code, name in sorted(END_NAMES.items()):
        n_code = int((reason == code).sum())
        if n_code:
            print(f"      {n_code:7,}  {name}")

    flags = tracks['samples']['sample_flags']
    n_corrected = int((flags & SAMPLE_MERGER_CORRECTED > 0).sum())
    n_decreased = int((flags & SAMPLE_MASS_DECREASED > 0).sum())
    print(f"  samples with a swallowed-BH mass removed : {n_corrected:,}")
    print(f"  samples with dM < 0 after correction     : {n_decreased:,}")
    print()
    return write_accretion_tracks_file(tracks, outpath, base_path, merger_file_path)


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('basePath',
                        help='BRAHMA run directory (contains blackhole_details.hdf5)')
    parser.add_argument('mergerFile',
                        help='bh-mergers_brahma_<run>_holodeck.hdf5 to align with')
    parser.add_argument('--save-path', default=None,
                        help='directory for the output file (default: next to mergerFile)')
    parser.add_argument('--outname', default=None, help='output filename')
    parser.add_argument('--details-file', default=None,
                        help='blackhole_details.hdf5 to read, for runs where it is '
                             'not inside basePath (e.g. one built by '
                             'consolidate_bh_details.py)')
    parser.add_argument('--window-gyr', type=float, default=None,
                        help='keep only this many Gyr of track after each merger '
                             '(default: all the way to the end of the simulation, '
                             'which costs little more because tracks are shared '
                             'between the mergers of one remnant)')
    args = parser.parse_args()

    build_accretion_tracks_file(
        args.basePath, args.mergerFile, save_path=args.save_path,
        outname=args.outname, details_path=args.details_file,
        window_gyr=np.inf if args.window_gyr is None else args.window_gyr)


if __name__ == '__main__':
    main()
