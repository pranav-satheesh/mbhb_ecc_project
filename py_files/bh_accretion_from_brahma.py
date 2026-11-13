#!/usr/bin/env python
"""
bh_accretion_from_brahma.py
===========================

Build the environmental accretion history B(t) of every merger in a
`bh-mergers_brahma_<run>_holodeck.hdf5` file written by
`bh_merger_file_from_brahma.py`, with all three history windows computed in the
same pass.  This replaces the two-step `bh_accretion_tracks_from_brahma.py` +
`kt_windows_from_tracks.py`.

Only the mergers in that file are processed, so the cuts it was written with
(descendant N_star >= 10, no seed-seed pairs, resolved progenitor hosts) carry
over unchanged, and row i here is row i there.

What is stored
--------------
    B(t) = Mdot_Bondi / M_BH^2 = 4 pi G^2 rho / c_s^3        [1 / (g s)], cgs

per `blackhole_details` sample.  It is the one per-sample quantity the accretion
model needs: the capped mass update, the Eddington ceilings and the CBD torque
normalisation are all built from B and the binary's own masses.  Because B does
not depend on the simulated BH's mass, a history can switch to another BH (the
chained window below) without changing the mass normalisation.

B is stored as float64.  Its values run 1e-62 to 1e-55, far below the smallest
float32 (1.4e-45), so float32 would round it to zero.

The details file's `BH_Mdot` column is the Bondi estimate, ~3 dex above the rate
BRAHMA applied, so B describes the gas supply, not the simulation's own
accretion.  `--with-diagnostics` also writes the applied rate (dM/dt from
`BH_Mass`, swallowed masses removed) and the raw columns.

Windows
-------
Every history starts at the remnant's (`BH_ID_remnant`) first details sample at
or after the merger, and ends by one of three rules:

    strict    at the next merger involving the remnant, whoever survives
    swallow   when the remnant is itself swallowed (BH_ID2 of a later merger)
    chained   at each swallow, continue with the BH that swallowed it (BH_ID1),
              until a BH reaches the end of its details record

Strict and swallow are contiguous slices of the remnant's samples with a shared
start index.  A chained history crosses several BHs, so it is a list of
segments, the first of which is the swallow window.  A sample at exactly the
swallow scale factor belongs to the swallower, so segments never overlap.

Details are loaded for every BH on any remnant's swallow chain, not only for the
remnants, so chained histories do not stop early for want of a successor.

Layout
------
Samples are stored once per BH in flat arrays (`block_*` gives each BH's span),
because many mergers share a remnant and many chains converge on the same
swallower.

    per sample   time_yr, bondi_coefficient
    per block    block_bh_id, block_offset, block_length
    per segment  segment_bh_id, segment_sample_offset, segment_sample_length,
                 segment_start_time_yr
    per merger   window_offset, strict_length, swallow_length,
                 chain_segment_offset, chain_segment_count, end reasons,
                 durations, merger_time_yr, BH_ID_remnant, ...

`read_accretion_history(path, row, window)` returns one merger's
(time since merger, B).  The `merger_file_sha256` attribute and `BH_ID_remnant`
let a reader confirm the file still matches the merger file it was built from.

Usage
-----
    python bh_accretion_from_brahma.py <basePath> <mergerFile> [options]

    python bh_accretion_from_brahma.py \
        /orange/lblecha/.../AREPO/SM5_TNG \
        Data/bh-mergers_brahma_SM5_TNG_holodeck.hdf5

Runs that ship only `blackhole_details/*.txt` need `consolidate_bh_details.py`
first, with its output passed as `--details-file`.  The details file is 3-6 GB
and its filtered columns are held in memory, so allow ~32 GB.
"""

import argparse
import datetime
import hashlib
import os
import sys
from collections import defaultdict

import h5py
import numpy as np

from bh_merger_file_from_brahma import load_bh_mergers

# --- CGS constants (same values as bh_merger_file_from_brahma) ---
MSUN = 1.988409870698051e33   # [g]
YR = 3.15576e7                # [s]
PC = 3.085678e18              # [cm]

# AREPO mass/time code units: 1e10 Msun/h and 0.978 Gyr/h -> the h cancels in Mdot
MDOT_CODE_TO_MSUN_PER_YR = 1.0e10 / 0.978e9   # = 10.2249
G_CODE = 43007.1              # G in (kpc/h) (km/s)^2 / (1e10 Msun/h)

# Cosmology integration, matching lambda_time_average._build_scale_factor_to_time_table
SECONDS_PER_YEAR = 3.155693e7
MPC_IN_KM = 3.0856775814913673e19

DETAILS_FIELDS = ['BH_ID', 'ScaleFactor', 'BH_Mass', 'BH_Mdot', 'Rho', 'cs']

# Two merger records closer than this in scale factor are the same event.  It keeps
# a merger from being its own "next merger" in the strict window.
SAME_EVENT_SCALE_FACTOR = 1e-8

# --- why the strict window stops, written as `strict_end_reason` ---
STRICT_NEXT_MERGER = 0
STRICT_END_OF_RECORD = 1
STRICT_NO_SAMPLES = 2
STRICT_END_NAMES = {STRICT_NEXT_MERGER: 'next merger involving the remnant',
                    STRICT_END_OF_RECORD: 'end of the remnant details record',
                    STRICT_NO_SAMPLES: 'no samples in the window'}

# --- why the chained window stops, written as `chained_end_reason` ---
CHAIN_END_OF_RECORD = 0
CHAIN_SUCCESSOR_MISSING = 1
CHAIN_NO_DETAILS = 2
CHAIN_END_NAMES = {CHAIN_END_OF_RECORD: 'last BH reached the end of its details record',
                   CHAIN_SUCCESSOR_MISSING: 'a swallowing BH has no details record',
                   CHAIN_NO_DETAILS: 'remnant has no details record'}

# --- per-sample flags, written as `sample_flags` with --with-diagnostics ---
SAMPLE_MERGER_CORRECTED = 1   # a swallowed BH's mass was subtracted here
SAMPLE_MASS_DECREASED = 2     # dM < 0 even after correction; mdot clipped to 0
SAMPLE_BLOCK_END = 4          # last sample of its BH's block, so dM/dt is unknown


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

def file_sha256(path, chunk_bytes=1 << 24):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_merger_targets(merger_file_path):
    """Remnant BH and merger scale factor of every row of a BH-merger file, plus
    the cosmology needed to put them on a cosmic-time axis."""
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


def swallow_events(raw_mergers):
    """When each swallowed BH was swallowed, and by which BH.

    Returns two dicts keyed by BH ID: the scale factor of its swallow and the
    surviving BH_ID1.  A BH is swallowed once, but the catalogue repeats some
    records, so the earliest is kept (the catalogue is sorted by scale factor).
    """
    swallow_scale_factor, swallower = {}, {}
    for scale_factor, survivor, swallowed in zip(raw_mergers['ScaleFactor'].tolist(),
                                                 raw_mergers['BH_ID1'].tolist(),
                                                 raw_mergers['BH_ID2'].tolist()):
        if swallowed not in swallow_scale_factor:
            swallow_scale_factor[swallowed] = scale_factor
            swallower[swallowed] = survivor
    return swallow_scale_factor, swallower


def merger_scale_factors_by_bh(raw_mergers):
    """Sorted scale factors of every merger each BH takes part in, on either side."""
    events = defaultdict(list)
    for scale_factor, first_bh, second_bh in zip(raw_mergers['ScaleFactor'].tolist(),
                                                 raw_mergers['BH_ID1'].tolist(),
                                                 raw_mergers['BH_ID2'].tolist()):
        events[first_bh].append(scale_factor)
        events[second_bh].append(scale_factor)
    return {bh_id: np.asarray(scale_factors) for bh_id, scale_factors in events.items()}


def swallowed_masses_by_survivor(raw_mergers):
    """{surviving BH: (scale factors, swallowed masses in code units)}, time-sorted.
    Used to remove merger-driven mass jumps from the applied dM/dt."""
    survivor = raw_mergers['BH_ID1'].astype(np.int64)
    order = np.lexsort((raw_mergers['ScaleFactor'], survivor))
    survivor = survivor[order]
    scale_factor = raw_mergers['ScaleFactor'][order].astype(float)
    swallowed_mass = raw_mergers['BH_Mass2'][order].astype(float)
    unique_survivor, start = np.unique(survivor, return_index=True)
    stop = np.append(start[1:], len(survivor))
    return {int(bh_id): (scale_factor[first:last], swallowed_mass[first:last])
            for bh_id, first, last in zip(unique_survivor, start, stop)}


def walk_swallow_chain(remnant_bh_id, merger_scale_factor, swallow_scale_factor, swallower):
    """(bh_id, start_scale_factor, end_scale_factor) for each BH a chained history
    passes through.  The last BH is never swallowed, so its end is inf."""
    segments = []
    bh_id, start = remnant_bh_id, merger_scale_factor
    visited = set()
    while True:
        if bh_id in visited:
            raise RuntimeError(f"swallow chain of BH {remnant_bh_id} revisits BH {bh_id}")
        visited.add(bh_id)
        end = max(swallow_scale_factor.get(bh_id, np.inf), start)
        segments.append((bh_id, start, end))
        if not np.isfinite(end):
            return segments
        bh_id, start = swallower[bh_id], end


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
            keep_chunks.append(np.isin(details_file['BH_ID'][start:stop], wanted))
        keep = np.concatenate(keep_chunks)
        n_keep = int(keep.sum())
        print(f"  {n_keep:,} rows belong to the {len(wanted):,} wanted BHs "
              f"({n_keep / max(n_rows, 1):.1%})")

        columns = {}
        for name in DETAILS_FIELDS:
            dtype = np.float64 if name == 'ScaleFactor' else (
                np.int64 if name == 'BH_ID' else np.float32)
            values = np.empty(n_keep, dtype=dtype)
            filled = 0
            for start in range(0, n_rows, chunk_rows):
                stop = min(start + chunk_rows, n_rows)
                chunk_keep = keep[start:stop]
                n_chunk = int(chunk_keep.sum())
                if n_chunk:
                    values[filled:filled + n_chunk] = details_file[name][start:stop][chunk_keep]
                    filled += n_chunk
            columns[name] = values

    bh_id = columns.pop('BH_ID')
    order = np.lexsort((columns['ScaleFactor'], bh_id))
    bh_id = bh_id[order]
    for name in list(columns):
        columns[name] = columns[name][order]

    # `ScaleFactor` is written with only ~6 decimals, so several consecutive BH
    # timesteps can land on one value -- 4% of the loaded rows in SM5_TNG and 13% in
    # SM5_LW10_LOWSPIN_RICH_TNG.  Each (BH, scale factor) group is collapsed to its LAST entry, the
    # most evolved state at that time, so every kept interval has non-zero length.
    if len(bh_id) > 1:
        repeats = (np.diff(bh_id) == 0) & (np.diff(columns['ScaleFactor']) == 0)
        is_last_at_this_time = np.append(~repeats, True)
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
# Applied accretion rate (diagnostics only)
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
            removed = np.bincount(interval[inside], weights=swallowed_mass_code[inside],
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
# Assembly
# -----------------------------------------------------------------------------

def build_accretion_histories(base_path, merger_file_path, details_path,
                              with_diagnostics=False):
    """B(t) samples and all three windows for every row of the merger file."""
    targets = load_merger_targets(merger_file_path)
    remnant_bh_id = targets['remnant_bh_id']
    merger_scale_factor = targets['merger_scale_factor']
    n_mergers = len(remnant_bh_id)
    hubble = targets['hubble_param']

    scale_factor_grid, cosmic_time_grid = scale_factor_to_time_table(
        hubble, targets['omega_matter'])
    merger_time_yr = np.interp(merger_scale_factor, scale_factor_grid, cosmic_time_grid)

    # The raw catalogue, not the merger file: the next merger or the swallow of a
    # remnant can be a merger that failed the merger-file cuts.
    raw_mergers = load_bh_mergers(base_path)
    swallow_scale_factor, swallower = swallow_events(raw_mergers)
    events_by_bh = merger_scale_factors_by_bh(raw_mergers)

    chains = [walk_swallow_chain(int(remnant), float(start), swallow_scale_factor, swallower)
              for remnant, start in zip(remnant_bh_id, merger_scale_factor)]
    earliest_needed = {}
    for chain in chains:
        for bh_id, start, _ in chain:
            earliest_needed[bh_id] = min(earliest_needed.get(bh_id, np.inf), start)
    n_remnants = len(np.unique(remnant_bh_id))
    print(f"  {n_mergers:,} mergers, {n_remnants:,} distinct remnant BHs, "
          f"{len(earliest_needed) - n_remnants:,} further BHs on their swallow chains")

    block_bh_id, block_start, block_stop, columns = load_details_for_bhs(
        details_path, earliest_needed.keys())
    details_time_yr = np.interp(columns['ScaleFactor'], scale_factor_grid, cosmic_time_grid)

    code_mass_to_g = 1.0e10 / hubble * MSUN
    mdot_code_to_cgs = MDOT_CODE_TO_MSUN_PER_YR * MSUN / YR
    if with_diagnostics:
        masses_by_survivor = swallowed_masses_by_survivor(raw_mergers)

    collected = defaultdict(list)
    stored_block = {}
    out_block_bh_id, out_block_offset, out_block_length = [], [], []
    total_samples = 0
    for block, bh_id in enumerate(block_bh_id.tolist()):
        entries = slice(block_start[block], block_stop[block])
        first = int(np.searchsorted(columns['ScaleFactor'][entries],
                                    earliest_needed[bh_id], side='left'))
        n_kept = entries.stop - entries.start - first
        if n_kept <= 0:
            continue
        keep = slice(entries.start + first, entries.stop)

        bh_mass_g = columns['BH_Mass'][keep].astype(np.float64) * code_mass_to_g
        mdot_bondi_cgs = columns['BH_Mdot'][keep].astype(np.float64) * mdot_code_to_cgs
        with np.errstate(divide='ignore', invalid='ignore'):
            collected['bondi_coefficient'].append(mdot_bondi_cgs / bh_mass_g**2)
        collected['time_yr'].append(details_time_yr[keep])
        collected['scalefactor'].append(columns['ScaleFactor'][keep])
        collected['rho'].append(columns['Rho'][keep])
        collected['cs'].append(columns['cs'][keep])

        if with_diagnostics:
            swallow_scale_factors, swallowed_mass = masses_by_survivor.get(
                bh_id, (np.empty(0), np.empty(0)))
            swallow_times_yr = np.interp(swallow_scale_factors, scale_factor_grid,
                                         cosmic_time_grid)
            # differenced over the whole block, so the first kept sample still sees
            # the entry before it
            mdot_applied, sample_flags = applied_mdot_of_block(
                details_time_yr[entries], columns['BH_Mass'][entries],
                swallow_times_yr, swallowed_mass)
            collected['mdot_applied'].append(
                (mdot_applied[first:] * code_mass_to_g / YR).astype(np.float32))
            collected['mdot_bondi'].append(mdot_bondi_cgs.astype(np.float32))
            # float64, not float32: a mass in grams passes float32's 3.4e38 ceiling at
            # 1.7e5 Msun, which is below BRAHMA's own seed mass
            collected['bh_mass'].append(bh_mass_g)
            collected['sample_flags'].append(sample_flags[first:])

        stored_block[bh_id] = (total_samples, n_kept)
        out_block_bh_id.append(bh_id)
        out_block_offset.append(total_samples)
        out_block_length.append(n_kept)
        total_samples += n_kept

    samples = {name: np.concatenate(parts) for name, parts in collected.items()}
    sample_scale_factor = samples['scalefactor']
    sample_time_yr = samples['time_yr']
    print(f"  {total_samples:,} samples over {len(out_block_bh_id):,} stored BH blocks")

    window_offset = np.zeros(n_mergers, dtype=np.int64)
    strict_length = np.zeros(n_mergers, dtype=np.int64)
    swallow_length = np.zeros(n_mergers, dtype=np.int64)
    strict_end_reason = np.full(n_mergers, STRICT_NO_SAMPLES, dtype=np.uint8)
    next_merger_scale_factor = np.full(n_mergers, np.inf)
    remnant_swallow_scale_factor = np.full(n_mergers, np.inf)
    chain_segment_offset = np.zeros(n_mergers, dtype=np.int64)
    chain_segment_count = np.zeros(n_mergers, dtype=np.int64)
    chained_end_reason = np.full(n_mergers, CHAIN_END_OF_RECORD, dtype=np.uint8)
    strict_duration_yr = np.zeros(n_mergers)
    swallow_duration_yr = np.zeros(n_mergers)
    chained_duration_yr = np.zeros(n_mergers)
    chained_max_gap_yr = np.full(n_mergers, np.inf)
    segment_bh_id, segment_sample_offset = [], []
    segment_sample_length, segment_start_time_yr = [], []

    for merger in range(n_mergers):
        start_scale_factor = merger_scale_factor[merger]
        start_time_yr = merger_time_yr[merger]
        later = events_by_bh.get(int(remnant_bh_id[merger]), np.empty(0))
        later = later[np.searchsorted(later, start_scale_factor + SAME_EVENT_SCALE_FACTOR,
                                      side='right'):]
        next_merger_scale_factor[merger] = later[0] if len(later) else np.inf
        remnant_swallow_scale_factor[merger] = chains[merger][0][2]

        chain_segment_offset[merger] = len(segment_bh_id)
        for hop, (bh_id, segment_start, segment_end) in enumerate(chains[merger]):
            if bh_id not in stored_block:
                chained_end_reason[merger] = (CHAIN_NO_DETAILS if hop == 0
                                              else CHAIN_SUCCESSOR_MISSING)
                break
            block_offset, block_length = stored_block[bh_id]
            block_scale_factor = sample_scale_factor[block_offset:block_offset + block_length]
            low = int(np.searchsorted(block_scale_factor, segment_start, side='left'))
            high = int(np.searchsorted(block_scale_factor, segment_end, side='left'))
            segment_bh_id.append(bh_id)
            segment_sample_offset.append(block_offset + low)
            segment_sample_length.append(max(high - low, 0))
            segment_start_time_yr.append(
                start_time_yr if hop == 0 else
                float(np.interp(segment_start, scale_factor_grid, cosmic_time_grid)))
        chain_segment_count[merger] = len(segment_bh_id) - chain_segment_offset[merger]
        if chain_segment_count[merger] == 0:
            continue

        first_segment = chain_segment_offset[merger]
        window_offset[merger] = segment_sample_offset[first_segment]
        swallow_length[merger] = segment_sample_length[first_segment]
        swallow_times = sample_time_yr[window_offset[merger]:
                                       window_offset[merger] + swallow_length[merger]]
        strict_length[merger] = int(np.searchsorted(
            sample_scale_factor[window_offset[merger]:
                                window_offset[merger] + swallow_length[merger]],
            next_merger_scale_factor[merger], side='left'))
        if strict_length[merger] > 0:
            strict_end_reason[merger] = (STRICT_NEXT_MERGER
                                         if np.isfinite(next_merger_scale_factor[merger])
                                         else STRICT_END_OF_RECORD)
            strict_duration_yr[merger] = swallow_times[strict_length[merger] - 1] - start_time_yr
        if swallow_length[merger] > 0:
            swallow_duration_yr[merger] = swallow_times[-1] - start_time_yr

        chained_times = np.concatenate([
            sample_time_yr[offset:offset + length] for offset, length in zip(
                segment_sample_offset[first_segment:first_segment + chain_segment_count[merger]],
                segment_sample_length[first_segment:first_segment + chain_segment_count[merger]])])
        if len(chained_times):
            chained_duration_yr[merger] = chained_times[-1] - start_time_yr
        if len(chained_times) > 1:
            chained_max_gap_yr[merger] = np.diff(chained_times).max()

    # Consistency check: B formed from Mdot_Bondi / M^2 in cgs should equal
    # 4 pi G^2 rho / c_s^3 in code units times one fixed unit conversion.
    with np.errstate(divide='ignore', invalid='ignore'):
        bondi_per_k = samples['bondi_coefficient'] / (
            samples['rho'].astype(np.float64) / samples['cs'].astype(np.float64)**3)
    finite = np.isfinite(bondi_per_k) & (bondi_per_k > 0)
    mass_unit = 1e10 * MSUN / hubble
    time_unit = (1e3 * PC / hubble) / 1e5
    expected_bondi_per_k = 4 * np.pi * G_CODE**2 * (mass_unit / time_unit) / mass_unit**2

    return {
        'samples': samples,
        'with_diagnostics': with_diagnostics,
        'block_bh_id': np.array(out_block_bh_id, dtype=np.int64),
        'block_offset': np.array(out_block_offset, dtype=np.int64),
        'block_length': np.array(out_block_length, dtype=np.int64),
        'segment_bh_id': np.array(segment_bh_id, dtype=np.int64),
        'segment_sample_offset': np.array(segment_sample_offset, dtype=np.int64),
        'segment_sample_length': np.array(segment_sample_length, dtype=np.int64),
        'segment_start_time_yr': np.array(segment_start_time_yr),
        'window_offset': window_offset,
        'strict_length': strict_length,
        'swallow_length': swallow_length,
        'chain_segment_offset': chain_segment_offset,
        'chain_segment_count': chain_segment_count,
        'strict_end_reason': strict_end_reason,
        'chained_end_reason': chained_end_reason,
        'strict_duration_yr': strict_duration_yr,
        'swallow_duration_yr': swallow_duration_yr,
        'chained_duration_yr': chained_duration_yr,
        'chained_max_gap_yr': chained_max_gap_yr,
        'next_merger_scalefactor': next_merger_scale_factor,
        'swallow_scalefactor': remnant_swallow_scale_factor,
        'merger_time_yr': merger_time_yr,
        'merger_scale_factor': merger_scale_factor,
        'remnant_bh_id': remnant_bh_id,
        'bondi_per_k': float(np.median(bondi_per_k[finite])),
        'bondi_per_k_rel_spread': float(np.std(bondi_per_k[finite])
                                        / np.median(bondi_per_k[finite])),
        'expected_bondi_per_k': expected_bondi_per_k,
        'details_scale_factor_max': float(columns['ScaleFactor'].max()),
        'targets': targets,
    }


def write_accretion_file(histories, outpath, base_path, details_path, merger_file_path):
    samples = histories['samples']
    targets = histories['targets']

    with h5py.File(outpath, 'w') as output:
        output.attrs['created'] = str(datetime.datetime.now())
        output.attrs['source'] = 'BRAHMA blackhole_details + blackhole_mergers'
        output.attrs['sim_name'] = targets['sim_name']
        output.attrs['basePath'] = base_path
        output.attrs['details_file'] = details_path
        output.attrs['merger_file'] = os.path.basename(merger_file_path)
        output.attrs['merger_file_sha256'] = file_sha256(merger_file_path)
        output.attrs['HubbleParam'] = targets['hubble_param']
        output.attrs['Omega0'] = targets['omega_matter']
        output.attrs['num_mergers'] = len(histories['remnant_bh_id'])
        output.attrs['num_samples'] = len(samples['time_yr'])
        output.attrs['num_blocks'] = len(histories['block_bh_id'])
        output.attrs['num_segments'] = len(histories['segment_bh_id'])
        output.attrs['with_diagnostics'] = histories['with_diagnostics']
        output.attrs['bondi_per_k'] = histories['bondi_per_k']
        output.attrs['bondi_per_k_expected'] = histories['expected_bondi_per_k']
        output.attrs['bondi_per_k_rel_spread'] = histories['bondi_per_k_rel_spread']
        output.attrs['strict_end_reason_codes'] = '; '.join(
            f'{code} = {name}' for code, name in sorted(STRICT_END_NAMES.items()))
        output.attrs['chained_end_reason_codes'] = '; '.join(
            f'{code} = {name}' for code, name in sorted(CHAIN_END_NAMES.items()))
        output.attrs['notes'] = (
            'bondi_coefficient B = Mdot_Bondi / M_BH^2 = 4 pi G^2 rho / c_s^3 in cgs. '
            'Mdot_Bondi is the details BH_Mdot column, ~3 dex above the rate BRAHMA '
            'applied, so B is the gas supply, not the simulated accretion. Rows align '
            'one-for-one with the merger file. Strict and swallow windows are '
            '[window_offset, window_offset + length) in the per-sample arrays; the '
            'chained window is the concatenation of its segments. A sample at exactly '
            'a swallow scale factor belongs to the swallowing BH. Nothing is assumed '
            'before the first or after the last sample.')
        if histories['with_diagnostics']:
            output.attrs['sample_flag_bits'] = (
                f'{SAMPLE_MERGER_CORRECTED} = swallowed-BH mass subtracted here; '
                f'{SAMPLE_MASS_DECREASED} = dM < 0 after correction, mdot clipped to 0; '
                f'{SAMPLE_BLOCK_END} = last sample of its block, mdot_applied is NaN')

        def write(name, data, shape, units):
            output.create_dataset(name, data=data, compression='gzip',
                                  compression_opts=4, shuffle=True)
            output[name].attrs['dataShape'] = shape
            output[name].attrs['units'] = units

        # --- per sample, flat and shared between mergers ---
        write('time_yr', samples['time_yr'], 'Nsamples', '[yr] cosmic time')
        write('bondi_coefficient', samples['bondi_coefficient'], 'Nsamples',
              '[1/(g s)] B = Mdot_Bondi / M_BH^2 = 4 pi G^2 K')
        if histories['with_diagnostics']:
            write('scalefactor', samples['scalefactor'], 'Nsamples', 'scale factor []')
            write('mdot_bondi', samples['mdot_bondi'], 'Nsamples',
                  '[g/s] details BH_Mdot = the BONDI estimate, not the applied rate')
            write('mdot_applied', samples['mdot_applied'], 'Nsamples',
                  '[g/s] dM/dt from details BH_Mass, merger jumps removed -- the '
                  'accretion rate BRAHMA applied')
            write('bh_mass', samples['bh_mass'], 'Nsamples', '[g]')
            write('rho', samples['rho'], 'Nsamples', 'AREPO code density, as stored')
            write('cs', samples['cs'], 'Nsamples', 'AREPO code sound speed, as stored')
            write('sample_flags', samples['sample_flags'], 'Nsamples',
                  'bit flags; see the sample_flag_bits attribute')

        # --- per stored block, one per BH ---
        write('block_bh_id', histories['block_bh_id'], 'Nblocks', 'BH ParticleID')
        write('block_offset', histories['block_offset'], 'Nblocks',
              'start index of this BH in the per-sample arrays')
        write('block_length', histories['block_length'], 'Nblocks', 'samples in block')

        # --- per chained-window segment ---
        write('segment_bh_id', histories['segment_bh_id'], 'Nsegments',
              'BH ParticleID followed in this segment')
        write('segment_sample_offset', histories['segment_sample_offset'], 'Nsegments',
              'start index of this segment in the per-sample arrays')
        write('segment_sample_length', histories['segment_sample_length'], 'Nsegments',
              'samples in this segment')
        write('segment_start_time_yr', histories['segment_start_time_yr'], 'Nsegments',
              '[yr] cosmic time this segment starts: the merger, or a hand-off')

        # --- per merger, aligned with the merger file ---
        write('BH_ID_remnant', histories['remnant_bh_id'], 'Nmrg', 'BH ParticleID')
        write('scalefactor_merger', histories['merger_scale_factor'], 'Nmrg',
              'scale factor of this merger')
        write('merger_time_yr', histories['merger_time_yr'], 'Nmrg',
              '[yr] cosmic time of the merger, the zero point of its history')
        write('window_offset', histories['window_offset'], 'Nmrg',
              'start index of the strict and swallow windows in the per-sample arrays')
        write('strict_length', histories['strict_length'], 'Nmrg',
              'samples in the strict window')
        write('swallow_length', histories['swallow_length'], 'Nmrg',
              'samples in the swallow window')
        write('chain_segment_offset', histories['chain_segment_offset'], 'Nmrg',
              'first segment of the chained window in the segment_* arrays')
        write('chain_segment_count', histories['chain_segment_count'], 'Nmrg',
              'segments in the chained window; 0 = no history')
        write('strict_end_reason', histories['strict_end_reason'], 'Nmrg',
              'see the strict_end_reason_codes attribute')
        write('chained_end_reason', histories['chained_end_reason'], 'Nmrg',
              'see the chained_end_reason_codes attribute')
        write('next_merger_scalefactor', histories['next_merger_scalefactor'], 'Nmrg',
              'next merger involving the remnant, inf if none')
        write('swallow_scalefactor', histories['swallow_scalefactor'], 'Nmrg',
              'when the remnant is swallowed, inf if never')
        write('strict_duration_yr', histories['strict_duration_yr'], 'Nmrg',
              '[yr] merger to the last sample of the strict window')
        write('swallow_duration_yr', histories['swallow_duration_yr'], 'Nmrg',
              '[yr] merger to the last sample of the swallow window')
        write('chained_duration_yr', histories['chained_duration_yr'], 'Nmrg',
              '[yr] merger to the last sample of the chained window')
        write('chained_max_gap_yr', histories['chained_max_gap_yr'], 'Nmrg',
              '[yr] largest gap between samples of the chained window, hand-offs '
              'included')

    print(f"Saved {outpath}")
    return outpath


def read_accretion_history(path, row, window='chained'):
    """(time since merger [yr], B [1/(g s)]) of merger `row` for one window:
    'strict', 'swallow' or 'chained'."""
    with h5py.File(path, 'r') as accretion_file:
        if window in ('strict', 'swallow'):
            offsets = [int(accretion_file['window_offset'][row])]
            lengths = [int(accretion_file[f'{window}_length'][row])]
        elif window == 'chained':
            first = int(accretion_file['chain_segment_offset'][row])
            count = int(accretion_file['chain_segment_count'][row])
            offsets = accretion_file['segment_sample_offset'][first:first + count].tolist()
            lengths = accretion_file['segment_sample_length'][first:first + count].tolist()
        else:
            raise ValueError(f"window must be 'strict', 'swallow' or 'chained', not {window!r}")
        merger_time_yr = float(accretion_file['merger_time_yr'][row])
        time_yr = [accretion_file['time_yr'][offset:offset + length]
                   for offset, length in zip(offsets, lengths)]
        bondi_coefficient = [accretion_file['bondi_coefficient'][offset:offset + length]
                             for offset, length in zip(offsets, lengths)]
    if not time_yr:
        return np.empty(0), np.empty(0)
    return np.concatenate(time_yr) - merger_time_yr, np.concatenate(bondi_coefficient)


def print_summary(histories):
    n_mergers = len(histories['remnant_bh_id'])
    print(f"\n  B = {histories['bondi_per_k']:.6e} x K   (expected "
          f"{histories['expected_bondi_per_k']:.6e}, rel spread "
          f"{histories['bondi_per_k_rel_spread']:.1e})")
    details_end = histories['details_scale_factor_max']
    if details_end < 0.99:
        print(f"  WARNING: the details record stops at z = {1 / details_end - 1:.2f}, "
              f"well before z = 0")
    for window in ('strict', 'swallow', 'chained'):
        duration = histories[f'{window}_duration_yr']
        has_history = duration > 0
        print(f"  {window:8s} window: {int(has_history.sum()):,} / {n_mergers:,} with "
              f"samples, median {np.median(duration[has_history]) / 1e6:,.1f} Myr")
    for title, reasons, names in (
            ('strict', histories['strict_end_reason'], STRICT_END_NAMES),
            ('chained', histories['chained_end_reason'], CHAIN_END_NAMES)):
        print(f"  {title} window ends:")
        for code, name in sorted(names.items()):
            print(f"      {int((reasons == code).sum()):7,}  {name}")
    hops = histories['chain_segment_count'] - 1
    print(f"  hand-offs per chained window: median {int(np.median(hops[hops >= 0]))}, "
          f"max {int(hops.max())}")
    gaps = histories['chained_max_gap_yr']
    gaps = gaps[np.isfinite(gaps)]
    print(f"  largest gap in a chained window: median {np.median(gaps) / 1e6:.3f} Myr, "
          f"max {gaps.max() / 1e6:.1f} Myr\n")


def build_accretion_file(base_path, merger_file_path, details_path=None, save_path=None,
                         outname=None, with_diagnostics=False):
    """Build and write the accretion file of one merger file; None if skipped."""
    base_path = os.path.join(base_path, '')
    sim_name = os.path.basename(os.path.normpath(base_path))
    if details_path is None:
        details_path = os.path.join(base_path, 'blackhole_details.hdf5')
    if not os.path.exists(details_path):
        print(f"\n=== {sim_name}: SKIPPED ===")
        print(f"  no BH details file at {details_path}; run consolidate_bh_details.py "
              f"and pass the result with --details-file")
        return None

    if save_path is None:
        save_path = os.path.dirname(os.path.abspath(merger_file_path))
    if outname is None:
        outname = f"bh-accretion_brahma_{sim_name}.hdf5"
    outpath = os.path.join(save_path, outname)

    print(f"\n=== BH accretion histories for {sim_name} ===")
    print(f"  merger file : {merger_file_path}")
    print(f"  details     : {details_path}")
    histories = build_accretion_histories(base_path, merger_file_path, details_path,
                                          with_diagnostics=with_diagnostics)
    print_summary(histories)
    return write_accretion_file(histories, outpath, base_path, details_path,
                                merger_file_path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('basePath', help='BRAHMA run directory')
    parser.add_argument('mergerFile', help='bh-mergers_brahma_<run>_holodeck.hdf5 to align with')
    parser.add_argument('--details-file', default=None,
                        help='blackhole_details.hdf5 to read when it is not inside basePath '
                             '(e.g. one built by consolidate_bh_details.py)')
    parser.add_argument('--save-path', default=None,
                        help='directory for the output file (default: next to mergerFile)')
    parser.add_argument('--outname', default=None, help='output filename')
    parser.add_argument('--with-diagnostics', action='store_true',
                        help='also write scalefactor, mdot_bondi, mdot_applied, bh_mass, '
                             'rho, cs and sample_flags per sample')
    args = parser.parse_args()

    outpath = build_accretion_file(args.basePath, args.mergerFile,
                                   details_path=args.details_file,
                                   save_path=args.save_path, outname=args.outname,
                                   with_diagnostics=args.with_diagnostics)
    if outpath is None:
        sys.exit(1)


if __name__ == '__main__':
    main()
