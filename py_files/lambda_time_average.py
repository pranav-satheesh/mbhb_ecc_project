"""Time-averaged Eddington ratios for BRAHMA black holes.

Why this exists
---------------
`simple_eddington_sampler.EddingtonSampler` is built from *snapshot* values of
`BH_Mdot / BH_MdotEddington` -- one instant per BH per snapshot.  Circumbinary-disk
torques act for Myr-Gyr, and CBD hardening is linear in accretion rate (adot ~ Mdot),
so the separation change over a coupling time T is

    Delta a  =  integral_0^T adot dt  ~  integral_0^T Mdot dt

and the Eddington ratio reproducing the right Delta a is the *time-weighted
arithmetic mean*

    <lambda>  =  integral Mdot dt  /  integral Mdot_Edd dt

not the median instantaneous lambda, and not <log lambda>.  Mdot_Edd stays inside
the integral because it is proportional to mass, which grows during outbursts.

Two independent measurements of lambda, and how they differ
----------------------------------------------------------
Both paths are provided so they can be compared directly, which is what
`test_eddington_sampler.ipynb` section 8 does.

1. `blackhole_details.hdf5` -- `DetailsAccretionHistories`.  ~10 kyr cadence, so it
   is the only source that can time-average over a window you choose.  Covers
   z >= 2 only.

2. The snapshots -- `snapshot_eddington_ratios`.  This is what the current sampler
   is built from: one instant per BH per snapshot, over the full z = 0 - 25 range.

Measured facts about how the two relate (see section 8 of the notebook, and re-run
`compare_details_to_snapshot` on any run before trusting them elsewhere):

  * details `BH_Mdot` reproduces snapshot `BH_MdotBondi` for 100% of live BHs to
    better than 0.01 dex, and details `BH_Mass` matches snapshot `BH_Mass` exactly.
  * snapshot `BH_MdotBondi` never exceeds `BH_MdotEddington` at any snapshot from
    z = 8 to z = 0, and no BH is ever at the Eddington cap -- so Eddington limiting
    is not what separates the two columns on this run.
  * the applied snapshot `BH_Mdot` sits *below* min(Bondi, Edd) for 42% (z = 0) to
    94% (z = 8) of BHs, by up to 7 dex.  The unsuppressed fraction grows with time.

A third route, `time_averaged_lambda_between_snapshots`, differences
`BH_CumMassGrowth_QM/RM` to get the exact integral of the *applied* rate over a
snapshot interval.  It is kept here as a cross-check on the details-based average.

Units
-----
Everything stays in AREPO code units, where

    lambda = BH_Mdot / (EDDINGTON_RATE_PER_UNIT_MASS * BH_Mass)

is dimensionless.  `EDDINGTON_RATE_PER_UNIT_MASS` is measured straight off the
snapshots and is exactly constant, since BH_MdotEddington is linear in BH_Mass.

Author: Pranav Satheesh
"""

from __future__ import annotations

import glob
import os
import re

import h5py
import numpy as np

__all__ = [
    "EDDINGTON_RATE_PER_UNIT_MASS",
    "list_snapshot_redshifts",
    "load_snapshot_black_holes",
    "measure_eddington_rate_per_unit_mass",
    "cosmic_time_at_redshift",
    "time_averaged_lambda_between_snapshots",
    "build_lambda_catalogue",
    "DetailsAccretionHistories",
    "variance_decomposition",
    "snapshot_eddington_ratios",
    "compare_details_to_snapshot",
    "median_lambda_versus_mass",
    "build_successor_map",
    "stitched_history",
]


# BH_MdotEddington / BH_Mass in AREPO code units, measured off the SM5_DFD_3_TNG
# snapshots (identical at every snapshot to 1 part in 1e5).  Equivalent to a
# radiative efficiency of 0.2, which is what `parameters-usedvalues` specifies.
EDDINGTON_RATE_PER_UNIT_MASS = 16.02677

# AREPO time unit is 0.978 Gyr / h.
CODE_TIME_IN_YEARS_TIMES_H = 0.978e9

# lambda is exactly zero for BHs that accreted nothing across a window.  Floor it
# here rather than dropping those BHs -- they are real, and they are precisely the
# quiescent population the whole exercise is about.
LAMBDA_FLOOR = 1e-10

SECONDS_PER_YEAR = 3.155693e7
MPC_IN_KM = 3.0856775814913673e19

# Fields needed to build a time-averaged lambda catalogue.
_CATALOGUE_FIELDS = ["ParticleIDs", "BH_Mass", "BH_Mdot", "BH_MdotEddington",
                     "BH_CumMassGrowth_QM", "BH_CumMassGrowth_RM", "BH_Progs"]


# ----------------------------------------------------------------------------
# snapshot access
# ----------------------------------------------------------------------------

def _snapshot_chunk_files(base_path, snapshot_number):
    """Return the `snap_NNN.*.hdf5` chunk files of one snapshot, in chunk order.

    A BRAHMA snapdir holds two complete copies of every particle: `snap_NNN.*` and
    `snap-groupordered_NNN.*`.  Globbing `*.hdf5` therefore returns each BH twice
    and silently doubles every count, so match the plain `snap_` prefix explicitly.
    """
    pattern = os.path.join(base_path, f"snapdir_{snapshot_number:03d}",
                           f"snap_{snapshot_number:03d}.*.hdf5")
    snapshot_files = glob.glob(pattern)
    if not snapshot_files:
        raise FileNotFoundError(f"no snapshot chunk files matching {pattern}")

    def chunk_number(path):
        return int(os.path.basename(path).split(".")[-2])

    return sorted(snapshot_files, key=chunk_number)


def list_snapshot_redshifts(base_path):
    """Return (snapshot_numbers, redshifts) for every snapdir under `base_path`."""
    snapshot_dirs = glob.glob(os.path.join(base_path, "snapdir_*"))
    snapshot_numbers = sorted(int(re.findall(r"(\d+)$", path)[0])
                              for path in snapshot_dirs)

    redshifts = []
    for snapshot_number in snapshot_numbers:
        with h5py.File(_snapshot_chunk_files(base_path, snapshot_number)[0], "r") as f:
            redshifts.append(float(f["Header"].attrs["Redshift"]))
    return np.asarray(snapshot_numbers), np.asarray(redshifts)


def load_snapshot_black_holes(base_path, snapshot_number, fields=None):
    """Return (dict of PartType5 fields, redshift) for one snapshot.

    Concatenates the snapshot's chunk files.  `fields` defaults to everything needed
    by `time_averaged_lambda_between_snapshots`.
    """
    fields = list(_CATALOGUE_FIELDS if fields is None else fields)
    chunk_files = _snapshot_chunk_files(base_path, snapshot_number)

    with h5py.File(chunk_files[0], "r") as first_file:
        redshift = float(first_file["Header"].attrs["Redshift"])

    blocks = {field: [] for field in fields}
    for path in chunk_files:
        with h5py.File(path, "r") as snapshot_file:
            if "PartType5" not in snapshot_file:
                continue
            for field in fields:
                blocks[field].append(np.asarray(snapshot_file["PartType5/" + field]))

    return {field: np.concatenate(values) for field, values in blocks.items()}, redshift


def measure_eddington_rate_per_unit_mass(base_path, snapshot_number):
    """Return BH_MdotEddington / BH_Mass in code units, read off one snapshot.

    Use this to verify `EDDINGTON_RATE_PER_UNIT_MASS` against whichever BRAHMA run
    you are analysing -- it encodes the run's radiative efficiency, and a run with a
    different `BlackHoleRadiativeEfficiency` gives a different value.
    """
    black_holes, _ = load_snapshot_black_holes(
        base_path, snapshot_number, fields=["BH_Mass", "BH_MdotEddington"])
    usable = (black_holes["BH_Mass"] > 0) & (black_holes["BH_MdotEddington"] > 0)
    return float(np.median(black_holes["BH_MdotEddington"][usable]
                           / black_holes["BH_Mass"][usable]))


# ----------------------------------------------------------------------------
# cosmology
# ----------------------------------------------------------------------------

def _build_scale_factor_to_time_table(hubble_param, omega_matter, n_points=8000):
    """Return (scale_factor_grid, cosmic_time_yr_grid) for interpolation.

    Flat LCDM, matter + lambda only; radiation is irrelevant over a > 0.03.
    """
    hubble_now_per_year = 100.0 * hubble_param / MPC_IN_KM * SECONDS_PER_YEAR
    omega_lambda = 1.0 - omega_matter

    scale_factor_grid = np.logspace(-6.0, 0.0, n_points)
    # dt/da = 1 / (a H(a));  H(a) = H0 sqrt(Om a^-3 + OL)
    hubble_at_a = hubble_now_per_year * np.sqrt(
        omega_matter * scale_factor_grid ** -3 + omega_lambda)
    dt_da = 1.0 / (scale_factor_grid * hubble_at_a)

    cosmic_time_yr_grid = np.concatenate(
        [[0.0], np.cumsum(0.5 * (dt_da[1:] + dt_da[:-1]) * np.diff(scale_factor_grid))])
    return scale_factor_grid, cosmic_time_yr_grid


def cosmic_time_at_redshift(redshift, hubble_param=0.6771, omega_matter=0.3089):
    """Return cosmic time in years at `redshift`, for a flat LCDM cosmology."""
    scale_factor_grid, cosmic_time_grid = _build_scale_factor_to_time_table(
        hubble_param, omega_matter)
    scale_factor = 1.0 / (1.0 + np.asarray(redshift, dtype=float))
    return np.interp(scale_factor, scale_factor_grid, cosmic_time_grid)


# ----------------------------------------------------------------------------
# the time-averaged lambda catalogue
# ----------------------------------------------------------------------------

def time_averaged_lambda_between_snapshots(
        base_path, early_snapshot, late_snapshot,
        hubble_param=0.6771, omega_matter=0.3089,
        eddington_rate_per_unit_mass=EDDINGTON_RATE_PER_UNIT_MASS):
    """Instantaneous and window-averaged lambda for BHs present in both snapshots.

    The window is the cosmic time between the two snapshots, ending at
    `late_snapshot`.  The averaged value is exact:

        <lambda> = accreted_mass / (Mdot_Edd_per_unit_mass * integral M dt)

    with `accreted_mass` read off `BH_CumMassGrowth_QM + BH_CumMassGrowth_RM` and
    `integral M dt` evaluated as window * (M_early + M_late) / 2 -- which is exact
    under the same piecewise-constant-Mdot assumption the average itself makes.

    BHs that swallowed another BH during the window are dropped: a merger transfers
    the swallowed BH's `BH_CumMassGrowth` to the remnant, which would otherwise be
    counted as accretion.  `BH_Progs` changing between the snapshots flags that.

    Every returned quantity is evaluated at `late_snapshot`, so
    `log_lambda_instant` and `log_lambda_time_averaged` describe the same BHs in the
    same (mass, z) bin and differ only in how lambda was measured -- which is the
    whole point of the comparison.

    Returns a dict of aligned per-BH arrays:

        bh_id                       ParticleID
        redshift                    redshift of `late_snapshot`
        log_mass_msun               log10 BH mass at `late_snapshot`
        log_lambda_instant          log10 of BH_Mdot / BH_MdotEddington, i.e. what
                                    the current snapshot-based sampler uses
        log_lambda_time_averaged    log10 of the window average defined above
        window_myr                  length of the averaging window
        mass_growth_factor          M_late / M_early, to spot BHs that grew a lot
    """
    early, redshift_early = load_snapshot_black_holes(base_path, early_snapshot)
    late, redshift_late = load_snapshot_black_holes(base_path, late_snapshot)
    if redshift_late >= redshift_early:
        raise ValueError("late_snapshot must be at lower redshift than early_snapshot")

    window_yr = float(
        cosmic_time_at_redshift(redshift_late, hubble_param, omega_matter)
        - cosmic_time_at_redshift(redshift_early, hubble_param, omega_matter))
    window_code_time = window_yr * hubble_param / CODE_TIME_IN_YEARS_TIMES_H

    cumulative_early = early["BH_CumMassGrowth_QM"] + early["BH_CumMassGrowth_RM"]
    cumulative_late = late["BH_CumMassGrowth_QM"] + late["BH_CumMassGrowth_RM"]

    # match the late snapshot's BHs back to the early one by ParticleID
    early_row_of_id = {int(bh_id): row for row, bh_id in enumerate(early["ParticleIDs"])}
    matched_row = np.array([early_row_of_id.get(int(bh_id), -1)
                            for bh_id in late["ParticleIDs"]])
    present_in_both = matched_row >= 0

    no_merger = np.zeros(len(matched_row), dtype=bool)
    no_merger[present_in_both] = (
        late["BH_Progs"][present_in_both]
        == early["BH_Progs"][matched_row[present_in_both]])
    usable = present_in_both & no_merger & (late["BH_Mass"] > 0)

    rows = matched_row[usable]
    mass_early = early["BH_Mass"][rows]
    mass_late = late["BH_Mass"][usable]
    accreted_mass = np.maximum(cumulative_late[usable] - cumulative_early[rows], 0.0)

    mean_mass_over_window = 0.5 * (mass_early + mass_late)
    lambda_time_averaged = accreted_mass / (eddington_rate_per_unit_mass
                                            * mean_mass_over_window * window_code_time)

    with np.errstate(divide="ignore", invalid="ignore"):
        lambda_instant = late["BH_Mdot"][usable] / late["BH_MdotEddington"][usable]

    n_usable = int(usable.sum())
    return {
        "bh_id": late["ParticleIDs"][usable],
        "redshift": np.full(n_usable, redshift_late),
        "log_mass_msun": np.log10(mass_late * 1e10 / hubble_param),
        "log_lambda_instant": np.log10(np.maximum(lambda_instant, LAMBDA_FLOOR)),
        "log_lambda_time_averaged": np.log10(np.maximum(lambda_time_averaged,
                                                        LAMBDA_FLOOR)),
        "window_myr": np.full(n_usable, window_yr / 1e6),
        "mass_growth_factor": mass_late / mass_early,
    }


def build_lambda_catalogue(base_path, max_redshift=7.0, min_redshift=0.0,
                           hubble_param=0.6771, omega_matter=0.3089, verbose=True):
    """Pool `time_averaged_lambda_between_snapshots` over consecutive snapshot pairs.

    Walks every adjacent pair of snapshots whose later member falls in
    [`min_redshift`, `max_redshift`] and concatenates the results, giving the flat
    (log_lambda, log_mass, redshift) layout `EddingtonSampler` expects.  Both
    `log_lambda_instant` and `log_lambda_time_averaged` come back, so the two
    samplers can be built from identical BHs and compared directly.

    Returns the same keys as `time_averaged_lambda_between_snapshots`, concatenated.
    """
    snapshot_numbers, redshifts = list_snapshot_redshifts(base_path)
    in_range = (redshifts <= max_redshift) & (redshifts >= min_redshift)
    late_indices = [index for index in np.flatnonzero(in_range) if index > 0]

    pooled = None
    for index in late_indices:
        early_snapshot = int(snapshot_numbers[index - 1])
        late_snapshot = int(snapshot_numbers[index])
        table = time_averaged_lambda_between_snapshots(
            base_path, early_snapshot, late_snapshot,
            hubble_param=hubble_param, omega_matter=omega_matter)
        if verbose:
            print(f"  snap {early_snapshot:>3d} -> {late_snapshot:>3d}   "
                  f"z = {redshifts[index]:5.2f}   "
                  f"window = {table['window_myr'][0]:7.1f} Myr   "
                  f"N = {len(table['bh_id']):6d}")
        if pooled is None:
            pooled = {key: [value] for key, value in table.items()}
        else:
            for key in pooled:
                pooled[key].append(table[key])

    if pooled is None:
        raise ValueError("no snapshot pair fell in the requested redshift range")
    return {key: np.concatenate(value) for key, value in pooled.items()}


# ----------------------------------------------------------------------------
# the details file -- Bondi rates only, used to justify a window length
# ----------------------------------------------------------------------------

class DetailsAccretionHistories:
    """Per-BH *Bondi* accretion time series from `blackhole_details.hdf5`.

    IMPORTANT: this is not the accretion rate BRAHMA applies.  The details file's
    `BH_Mdot` column is the Bondi estimate -- it reproduces snapshot `BH_MdotBondi`
    exactly, while the applied `BH_Mdot` is suppressed below it by up to 5 dex in a
    way that cannot be recovered from the columns details stores.  Use
    `build_lambda_catalogue` for actual Eddington ratios.

    What this class *is* good for: the details file samples the gas supply every
    ~10 kyr, so it measures how fast accretion conditions fluctuate.  That
    correlation time is what tells you whether a given averaging window is long
    enough to have averaged anything, and it is not measurable from snapshots ~1 Gyr
    apart.
    """

    def __init__(self, details_path, hubble_param=0.6771, omega_matter=0.3089,
                 eddington_rate_per_unit_mass=EDDINGTON_RATE_PER_UNIT_MASS,
                 verbose=True):
        self.eddington_rate_per_unit_mass = float(eddington_rate_per_unit_mass)
        self.hubble_param = float(hubble_param)

        with h5py.File(details_path, "r") as details_file:
            bh_id = np.asarray(details_file["BH_ID"])
            scale_factor = np.asarray(details_file["ScaleFactor"])
            bh_mass_code = np.asarray(details_file["BH_Mass"])
            mdot_code = np.asarray(details_file["BH_Mdot"])

        self._scale_factor_grid, self._cosmic_time_grid = \
            _build_scale_factor_to_time_table(hubble_param, omega_matter)
        cosmic_time_yr = np.interp(scale_factor, self._scale_factor_grid,
                                   self._cosmic_time_grid)

        # one contiguous, time-ordered block per BH
        sort_order = np.lexsort((cosmic_time_yr, bh_id))
        self.bh_id = bh_id[sort_order]
        self.cosmic_time_yr = cosmic_time_yr[sort_order]
        self.bh_mass_code = bh_mass_code[sort_order]
        self.mdot_code = mdot_code[sort_order]

        self.unique_bh_id, block_start = np.unique(self.bh_id, return_index=True)
        self._block_start = block_start
        self._block_stop = np.append(block_start[1:], len(self.bh_id))

        self.redshift_range = (1.0 / scale_factor.max() - 1.0,
                               1.0 / scale_factor.min() - 1.0)
        if verbose:
            print(self.summary())

    def cosmic_time_at_redshift(self, redshift):
        """Return cosmic time in yr at `redshift`, on this object's cosmology."""
        scale_factor = 1.0 / (1.0 + np.asarray(redshift, dtype=float))
        return np.interp(scale_factor, self._scale_factor_grid, self._cosmic_time_grid)

    def history_of(self, bh_id):
        """Return one BH's full record as a dict of `cosmic_time_yr`, `lambda_edd`,
        `log_mass_msun`.

        This is the raw time series behind the averaging -- use it to show what a
        single BH's accretion actually looks like, and how much of its structure a
        given window smooths over.
        """
        matches = np.flatnonzero(self.unique_bh_id == np.int64(bh_id))
        if matches.size == 0:
            raise KeyError(f"BH_ID {bh_id} is not in the details file")
        block = matches[0]
        entries = slice(self._block_start[block], self._block_stop[block])

        mass_code = self.bh_mass_code[entries]
        return {
            "bh_id": np.int64(bh_id),
            "cosmic_time_yr": self.cosmic_time_yr[entries],
            "lambda_edd": self.mdot_code[entries] / (self.eddington_rate_per_unit_mass
                                                     * mass_code),
            "log_mass_msun": np.log10(mass_code * 1e10 / self.hubble_param),
        }

    def running_average_lambda(self, bh_id, window_myr):
        """Return (cosmic_time_yr, <lambda>) for one BH, averaged over a trailing window.

        The average is the same time-weighted arithmetic mean `sample_at_redshift`
        uses, evaluated at every entry rather than at one anchor -- so this is the
        curve the sampler would see if it queried that BH continuously.
        """
        history = self.history_of(bh_id)
        times = history["cosmic_time_yr"]
        window_yr = float(window_myr) * 1e6

        block = np.flatnonzero(self.unique_bh_id == np.int64(bh_id))[0]
        entries = slice(self._block_start[block], self._block_stop[block])
        mdot = self.mdot_code[entries]
        mass = self.bh_mass_code[entries]

        # entry i is valid until entry i+1; give the final entry the median width
        durations = np.diff(times, append=times[-1] + np.median(np.diff(times))
                            if times.size > 1 else times[-1] + window_yr)
        accreted = np.cumsum(mdot * durations)
        mass_integral = np.cumsum(mass * durations)
        elapsed = np.cumsum(durations)

        window_start = np.searchsorted(times, times - window_yr, side="left")
        before = np.maximum(window_start - 1, 0)
        no_history = window_start == 0

        delta_accreted = np.where(no_history, accreted, accreted - accreted[before])
        delta_mass = np.where(no_history, mass_integral,
                              mass_integral - mass_integral[before])
        delta_time = np.where(no_history, elapsed, elapsed - elapsed[before])

        with np.errstate(divide="ignore", invalid="ignore"):
            averaged = delta_accreted / (self.eddington_rate_per_unit_mass * delta_mass)
        return times, np.where(delta_time > 0, averaged, np.nan)

    def sample_at_redshift(self, redshift, window_myr=100.0,
                           min_coverage_fraction=0.5, min_entries=4):
        """Instantaneous and time-averaged lambda for every BH alive at `redshift`.

        For each BH the window is the `window_myr` of cosmic time *ending* at
        `redshift`.  Each detail entry is weighted by the time it represents -- the
        interval until the next entry -- rather than counted equally.  That
        weighting matters: detail entries are spaced by the BH's own timestep, which
        shortens exactly when accretion is extreme, so an unweighted mean over rows
        is biased high.

        Returns a dict of per-BH arrays, all the same length:

            bh_id                       BH ParticleID
            log_mass_msun               log10 BH mass at `redshift`
            log_lambda_instant          log10 lambda from the entry at `redshift`
            log_lambda_time_averaged    log10 of <Mdot>_dt / <Mdot_Edd>_dt, the
                                        arithmetic average CBD hardening responds to
            mean_log_lambda             time-weighted mean of log10 lambda, i.e. the
                                        geometric average, kept for contrast
            within_bh_log_variance      time-weighted variance of log10 lambda
                                        inside the window, per BH
            coverage_fraction           fraction of the window the record spans
            n_entries                   detail entries inside the window

        BHs covering less than `min_coverage_fraction` of the window are dropped: a
        partial window is not an average over the coupling time.
        """
        anchor_time_yr = float(self.cosmic_time_at_redshift(redshift))
        window_yr = float(window_myr) * 1e6
        window_start_yr = anchor_time_yr - window_yr

        bh_id_out = []
        log_mass_out = []
        log_lambda_instant_out = []
        log_lambda_averaged_out = []
        mean_log_out = []
        variance_out = []
        coverage_out = []
        n_entries_out = []

        for block_start, block_stop in zip(self._block_start, self._block_stop):
            times = self.cosmic_time_yr[block_start:block_stop]

            last_index = np.searchsorted(times, anchor_time_yr, side="right") - 1
            if last_index < 0:
                continue
            # include the entry straddling the window start: it is valid during the
            # early part of the window even though its timestamp precedes it
            first_index = max(
                np.searchsorted(times, window_start_yr, side="right") - 1, 0)
            n_entries = last_index - first_index + 1
            if n_entries < min_entries:
                continue

            # entry i is valid from times[i] until times[i+1]; the last runs to the
            # anchor.  Clipping handles the partial intervals at both ends.
            interval_edges = np.append(times[first_index:last_index + 1],
                                       anchor_time_yr)
            interval_edges = np.clip(interval_edges, window_start_yr, anchor_time_yr)
            time_weights = np.diff(interval_edges)

            covered_time_yr = time_weights.sum()
            if covered_time_yr <= 0:
                continue
            coverage_fraction = covered_time_yr / window_yr
            if coverage_fraction < min_coverage_fraction:
                continue

            window_slice = slice(block_start + first_index,
                                 block_start + last_index + 1)
            mdot_window = self.mdot_code[window_slice]
            mass_window = self.bh_mass_code[window_slice]

            # <lambda> = integral Mdot dt / integral Mdot_Edd dt
            mean_mdot = np.sum(mdot_window * time_weights) / covered_time_yr
            mean_mass = np.sum(mass_window * time_weights) / covered_time_yr
            if mean_mass <= 0:
                continue
            lambda_time_averaged = mean_mdot / (self.eddington_rate_per_unit_mass
                                                * mean_mass)

            lambda_window = mdot_window / (self.eddington_rate_per_unit_mass
                                           * mass_window)
            log_lambda_window = np.log10(np.maximum(lambda_window, LAMBDA_FLOOR))
            mean_log = np.sum(log_lambda_window * time_weights) / covered_time_yr
            variance = np.sum((log_lambda_window - mean_log) ** 2
                              * time_weights) / covered_time_yr

            bh_id_out.append(self.bh_id[block_start])
            log_mass_out.append(mass_window[-1])
            log_lambda_instant_out.append(log_lambda_window[-1])
            log_lambda_averaged_out.append(max(lambda_time_averaged, LAMBDA_FLOOR))
            mean_log_out.append(mean_log)
            variance_out.append(variance)
            coverage_out.append(coverage_fraction)
            n_entries_out.append(n_entries)

        mass_code_to_msun = 1e10 / self.hubble_param
        return {
            "redshift": float(redshift),
            "window_myr": float(window_myr),
            "bh_id": np.asarray(bh_id_out, dtype=np.int64),
            "log_mass_msun": np.log10(np.asarray(log_mass_out) * mass_code_to_msun),
            "log_lambda_instant": np.asarray(log_lambda_instant_out),
            "log_lambda_time_averaged": np.log10(np.asarray(log_lambda_averaged_out)),
            "mean_log_lambda": np.asarray(mean_log_out),
            "within_bh_log_variance": np.asarray(variance_out),
            "coverage_fraction": np.asarray(coverage_out),
            "n_entries": np.asarray(n_entries_out, dtype=int),
        }

    def sample_at_many_redshifts(self, redshifts, window_myr=100.0,
                                 min_coverage_fraction=0.5, verbose=True):
        """Pool `sample_at_redshift` over several redshifts into one flat table.

        Returns the same keys, concatenated, with `redshift` becoming a per-entry
        array -- the layout `EddingtonSampler` expects.
        """
        pooled = None
        redshift_per_entry = []

        for redshift in np.atleast_1d(redshifts):
            table = self.sample_at_redshift(
                redshift, window_myr=window_myr,
                min_coverage_fraction=min_coverage_fraction)
            n_bh = len(table["bh_id"])
            if verbose:
                print(f"  z = {redshift:5.2f}: {n_bh:6d} BHs covering >= "
                      f"{min_coverage_fraction:.0%} of a {window_myr:.0f} Myr window")
            if n_bh == 0:
                continue
            redshift_per_entry.append(np.full(n_bh, float(redshift)))
            arrays = {key: value for key, value in table.items()
                      if isinstance(value, np.ndarray)}
            if pooled is None:
                pooled = {key: [value] for key, value in arrays.items()}
            else:
                for key in pooled:
                    pooled[key].append(arrays[key])

        if pooled is None:
            raise ValueError("no BH passed the coverage cut at any redshift")
        result = {key: np.concatenate(value) for key, value in pooled.items()}
        result["redshift"] = np.concatenate(redshift_per_entry)
        result["window_myr"] = float(window_myr)
        return result

    def summary(self):
        return "\n".join([
            "DetailsAccretionHistories  (blackhole_details.hdf5)",
            f"  detail entries : {len(self.bh_id):,}",
            f"  unique BHs     : {len(self.unique_bh_id):,} "
            f"({len(self.bh_id) / len(self.unique_bh_id):.0f} entries each)",
            f"  redshift       : {self.redshift_range[0]:.2f} .. "
            f"{self.redshift_range[1]:.2f}   (no coverage below z = "
            f"{self.redshift_range[0]:.2f})",
        ])


def variance_decomposition(variability_table):
    """Split the scatter in log10 lambda into within-BH and between-BH parts.

        Var(log lambda) = Var_between-BH + E[Var_within-BH]

    The within-BH term is one BH's accretion fluctuating in time.  It is real
    variability, but it is not diversity *between* binaries, and a CBD coupled for
    longer than the fluctuation timescale averages over it.  If this term dominates,
    much of the spread the snapshot-based sampler hands to holodeck is temporal
    noise being read as population scatter.

    Takes the dict from `DetailsAccretionHistories.sample_at_redshift`.
    Returns the three variances in dex^2 plus the within-BH fraction.
    """
    mean_within_variance = float(np.mean(variability_table["within_bh_log_variance"]))
    between_variance = float(np.var(variability_table["mean_log_lambda"]))
    total_variance = between_variance + mean_within_variance

    return {
        "within_bh_variance": mean_within_variance,
        "between_bh_variance": between_variance,
        "total_variance": total_variance,
        "within_bh_fraction": mean_within_variance / total_variance,
        "within_bh_scatter_dex": float(np.sqrt(mean_within_variance)),
        "between_bh_scatter_dex": float(np.sqrt(between_variance)),
    }


# ----------------------------------------------------------------------------
# snapshot-side lambda, and the details-vs-snapshot comparison
# ----------------------------------------------------------------------------

def snapshot_eddington_ratios(base_path, snapshot_number, hubble_param=0.6771):
    """Return the per-BH lambda table for one snapshot -- the current sampler's input.

    lambda is `BH_Mdot / BH_MdotEddington` straight from the snapshot, i.e. the
    *applied* accretion rate.  The snapshot BH list also defines which BHs are alive
    at this redshift: `blackhole_details.hdf5` contains every BH that ever existed,
    including ones already swallowed, so matching against this list is what selects
    the live population.

    Returns a dict with `bh_id`, `log_lambda`, `log_mass_msun`, `redshift`, plus the
    raw `bondi_rate` and `eddington_rate` so the Bondi/Eddington/applied comparison
    can be made without re-reading the snapshot.
    """
    black_holes, redshift = load_snapshot_black_holes(
        base_path, snapshot_number,
        fields=["ParticleIDs", "BH_Mass", "BH_Mdot", "BH_MdotBondi",
                "BH_MdotEddington"])

    with np.errstate(divide="ignore", invalid="ignore"):
        lambda_applied = black_holes["BH_Mdot"] / black_holes["BH_MdotEddington"]

    return {
        "bh_id": black_holes["ParticleIDs"],
        "log_lambda": np.log10(np.maximum(lambda_applied, LAMBDA_FLOOR)),
        "log_mass_msun": np.log10(black_holes["BH_Mass"] * 1e10 / hubble_param),
        "redshift": redshift,
        "applied_rate": black_holes["BH_Mdot"],
        "bondi_rate": black_holes["BH_MdotBondi"],
        "eddington_rate": black_holes["BH_MdotEddington"],
    }


def compare_details_to_snapshot(details_table, snapshot_table):
    """Match a details-derived table to a snapshot table, BH by BH.

    Both arguments are the dicts returned by
    `DetailsAccretionHistories.sample_at_redshift` and
    `snapshot_eddington_ratios`, at the same redshift.  Only BHs present in the
    snapshot are kept, since those are the ones alive at that redshift.

    Returns a dict of aligned arrays: `bh_id`, `log_mass_msun`,
    `log_lambda_details_instant`, `log_lambda_details_averaged`,
    `log_lambda_snapshot`, and the ratios `log_ratio_instant` /
    `log_ratio_averaged` (details minus snapshot, in dex).
    """
    snapshot_row_of_id = {int(bh_id): row
                          for row, bh_id in enumerate(snapshot_table["bh_id"])}
    matched_row = np.array([snapshot_row_of_id.get(int(bh_id), -1)
                            for bh_id in details_table["bh_id"]])
    alive = matched_row >= 0
    rows = matched_row[alive]

    log_lambda_snapshot = snapshot_table["log_lambda"][rows]
    details_instant = details_table["log_lambda_instant"][alive]
    details_averaged = details_table["log_lambda_time_averaged"][alive]

    return {
        "bh_id": details_table["bh_id"][alive],
        "log_mass_msun": snapshot_table["log_mass_msun"][rows],
        "log_lambda_details_instant": details_instant,
        "log_lambda_details_averaged": details_averaged,
        "log_lambda_snapshot": log_lambda_snapshot,
        "log_ratio_instant": details_instant - log_lambda_snapshot,
        "log_ratio_averaged": details_averaged - log_lambda_snapshot,
        "n_details": int(len(details_table["bh_id"])),
        "n_alive": int(alive.sum()),
    }


def median_lambda_versus_mass(log_mass_msun, log_lambda, mass_edges, min_count=20):
    """Median and 16-84% range of log10 lambda in bins of BH mass.

    Returns (mass_centres, median, low_percentile, high_percentile, count), with
    NaN in bins holding fewer than `min_count` BHs.  This is the lambda(M) curve at
    one redshift; call it per snapshot to build lambda(M, z).
    """
    mass_edges = np.asarray(mass_edges, dtype=float)
    n_bins = len(mass_edges) - 1
    mass_centres = 0.5 * (mass_edges[:-1] + mass_edges[1:])

    median = np.full(n_bins, np.nan)
    low = np.full(n_bins, np.nan)
    high = np.full(n_bins, np.nan)
    count = np.zeros(n_bins, dtype=int)

    bin_index = np.clip(np.digitize(log_mass_msun, mass_edges) - 1, 0, n_bins - 1)
    inside = (log_mass_msun >= mass_edges[0]) & (log_mass_msun <= mass_edges[-1])

    for index in range(n_bins):
        in_bin = inside & (bin_index == index)
        count[index] = in_bin.sum()
        if count[index] >= min_count:
            low[index], median[index], high[index] = np.percentile(
                log_lambda[in_bin], [16, 50, 84])

    return mass_centres, median, low, high, count


# ----------------------------------------------------------------------------
# following a BH past its own mergers
# ----------------------------------------------------------------------------

def build_successor_map(base_path):
    """Return {swallowed_bh_id: surviving_bh_id} from the raw AREPO merger catalogue.

    `blackhole_mergers.hdf5` stores each BH-BH merger as an (BH_ID1, BH_ID2) pair.
    BH_ID1 is the survivor and BH_ID2 is swallowed -- verified on SM5_TNG, where
    BH_ID1's details record continues past the merger for 99.9% of rows and BH_ID2's
    for 0.0%.  Chaining through this map lets a BH be followed to z = 0 even though
    its own ParticleID stops appearing.

    Uses the simulation's own output, not a derived merger file, so it does not
    depend on any particular merger-catalogue schema.
    """
    merger_path = os.path.join(base_path, "blackhole_mergers.hdf5")
    with h5py.File(merger_path, "r") as merger_file:
        swallowed = np.asarray(merger_file["BH_ID2"])
        survivor = np.asarray(merger_file["BH_ID1"])
        scale_factor = np.asarray(merger_file["ScaleFactor"])

    successor_of = {}
    for row in np.argsort(scale_factor):          # earliest merger wins
        successor_of.setdefault(int(swallowed[row]), int(survivor[row]))
    return successor_of


def stitched_history(histories, bh_id, successor_of, max_hops=200):
    """Concatenate a BH's accretion record with those of the BHs that swallow it.

    Returns a dict of `cosmic_time_yr`, `mdot_code`, `bh_mass_code`, `bh_id_used`
    (which BH each entry came from) and `n_hops`.

    CAVEAT, and it is a modelling choice rather than a detail: after a hop the
    record belongs to a *different, more massive* BH.  Using it says "the gas supply
    at this location keeps being traced by whichever BH now sits there", which is
    reasonable for a circumbinary disk that outlives the binary, but it is not the
    same object's disk.  Check `n_hops` before leaning on a long track.
    """
    times, mdot, mass, source = [], [], [], []
    current = int(bh_id)
    latest_time = -np.inf
    hops = 0

    while hops <= max_hops:
        block = np.flatnonzero(histories.unique_bh_id == np.int64(current))
        if block.size == 0:
            break
        entries = slice(histories._block_start[block[0]],
                        histories._block_stop[block[0]])
        block_times = histories.cosmic_time_yr[entries]
        keep = block_times > latest_time            # never step backwards in time
        if keep.any():
            times.append(block_times[keep])
            mdot.append(histories.mdot_code[entries][keep])
            mass.append(histories.bh_mass_code[entries][keep])
            source.append(np.full(keep.sum(), current, dtype=np.int64))
            latest_time = block_times[keep][-1]

        successor = successor_of.get(current)
        if successor is None:
            break
        current = successor
        hops += 1

    if not times:
        empty = np.array([])
        return dict(cosmic_time_yr=empty, mdot_code=empty, bh_mass_code=empty,
                    bh_id_used=empty.astype(np.int64), n_hops=0)

    return dict(cosmic_time_yr=np.concatenate(times),
                mdot_code=np.concatenate(mdot),
                bh_mass_code=np.concatenate(mass),
                bh_id_used=np.concatenate(source),
                n_hops=hops)
