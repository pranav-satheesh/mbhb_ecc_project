#!/usr/bin/env python
"""
bh_merger_file_from_brahma.py
=============================

Build a BH-merger file for a BRAHMA run that carries the *same* subhalo
information as the `galaxy-mergers_brahma_<run>_holodeck.hdf5` files, so it can
be dropped straight into `holodeck.discrete.population.Pop_cosmosim`.

Where the galaxy-merger file starts from SubLink galaxy mergers and then asks
"which BHs are in these subhalos", this script goes the other way: it starts
from the BH merger events the simulation actually recorded, and asks "which
galaxy did this BH merger happen in".

The pipeline, in the order the code runs it
-------------------------------------------
1. READ         `blackhole_mergers.hdf5` (or the raw `blackhole_mergers_*.txt`)
                and the per-snapshot BH ParticleID -> Subfind index map in
                `bhdata_with_subhalos/`.
                    -> load_bh_mergers, build_bh_to_subhalo_maps
2. BRACKET      place every merger between the two snapshots it falls between,
                (snap_before, snap_after).
                    -> bracket_mergers
3. CHAIN        group mergers that share a BH inside one snapshot gap.  A chain
                of n mergers involves n+1 BHs that all end up as a single BH, so
                `chain_size > 1` flags a multi-BH (triple or higher) interaction.
                    -> find_bh_merger_chains
4. DESCENDANT   look the *end-of-chain* BH up at snap_after and take its subhalo
                as the host galaxy of every merger in that chain.
                    -> find_descendant_subhalos
5. PROGENITORS  track BH_ID1 and BH_ID2 back to snap_after's predecessor and
                read each one's host off the same BH -> Subfind map.  A BH that
                was seeded inside the snapshot gap has no host there; it is
                flagged rather than filled in from somewhere else.
                    -> find_bh_progenitor_subhalos
6. FLAG / CUT   mark seeding artefacts (`seed_seed`) and BH mergers with no
                accompanying galaxy merger (`same_subhalo`); drop on request.
                    -> flag_seeding_artefacts
7. RECORD       read the subhalo catalog fields for all three components,
                convert to CGS, write.
                    -> gather_subhalo_properties, build_bh_merger_file

Component axis convention (identical to the galaxy-merger files)
----------------------------------------------------------------
    index 0 = FIRST_PROGENITOR   subhalo hosting BH_ID1 at snap_before
    index 1 = NEXT_PROGENITOR    subhalo hosting BH_ID2 at snap_before, -1 when
                                 that BH was seeded inside the snapshot gap or
                                 sits in no Subfind subhalo
    index 2 = DESCENDANT         subhalo of the end-of-chain BH at snap_after

Both progenitors therefore sit at the SAME snapshot, which is what makes the
BH-BH separation in `sepa_bh_prog` well defined.  With `--progenitor-scheme tree`
indices 0 and 1 revert to the descendant's FirstProgenitor / NextProgenitor in
the SubLink tree, which can sit at different snapshots.

Note the ordering this implies: index 0 is BH_ID1's galaxy, NOT the more massive
one.  That makes the component axis consistent -- SubhaloBHMass[:, 0] is BH_ID1
and SubhaloMassType[:, :, 0] is the galaxy BH_ID1 was in -- which the tree scheme
could not offer, since it paired BH_Mass1 with whichever branch the tree called
first.  The price is that `ProgMassRatio` (= npMass / fpMass) is no longer
bounded by 1: on SM5_TNG it exceeds 1 for 33% of resolved pairs, versus 4% under
the tree scheme.  Take min(r, 1/r) if you want the mass ratio as a ratio.

Where each host comes from
--------------------------
Both numbers below are measured in
notebooks/chain_mergers_and_unresolved_hosts.ipynb.

The DESCENDANT comes from the BH particles, but only after following the chain.
Taking BH_ID1 at face value fails for 14.7% of mergers in SM5_TNG, because that
BH is often swallowed AGAIN before snap_after is written, so its particle no
longer exists there.  (`merger_statistics_subhalo_remnants.npy` does NOT rescue
these: it stores -1 for exactly the same rows -- notebook section 4b.)  Following
the chain to the BH left standing takes descendant resolution from ~85% to
~99.9%.

The PROGENITORS come from the BH particles too: BH_ID1 and BH_ID2 are looked up
in the snap_before BH -> Subfind map, so indices 0 and 1 are the galaxies those
two specific BHs lived in.  The cost is that a BH seeded BETWEEN snap_before and
the merger did not exist yet and has no host to find -- 26% of mergers have at
least one such BH.  Those rows are FLAGGED (`prog_seeded_in_gap`, `prog_origin`)
and left at -1 rather than filled in, so the population can be cut post-hoc.

`--progenitor-scheme tree` goes back to the older scheme, which reads the
descendant's FirstProgenitor / NextProgenitor off the SubLink tree.  It always
finds a host, including for a gap-seeded BH -- but that host is whichever galaxy
the tree says merged, not the galaxy the BH was in, and the two progenitors can
land on different snapshots.

Seeding artefacts (Kelley+2017 sec 2.1)
---------------------------------------
BRAHMA seeds a BH of `SeedBlackHoleMass` in every FoF group above
`MinFoFMassForNewSeed`.  For SM5_TNG that is 1.48e5 Msun in groups above 7.4e10
Msun -- essentially the Illustris values Kelley, Blecha & Hernquist used.  Many of
those seeds land in transient or low-mass satellite subhalos and merge before
accreting anything, which produces "mergers" that are artefacts of the seeding
prescription.  On SM5_TNG, 26% of all mergers have BOTH BHs still at exactly
M_seed, and 20% of the catalog sits at q = 1.000 for that reason alone.

Flags are always written so the population can be cut post-hoc:
    seed_seed           1 = both BHs still at the seeding mass
    same_subhalo        1 = no subhalo merger accompanied the BH merger, i.e.
                            both BHs already shared one subhalo at snap_before
    prog_seeded_in_gap  1 = this BH was seeded inside the snapshot gap, so it has
                            no progenitor host (per component)
    prog_origin         why each progenitor was or was not resolved (ORIGIN_*)

Recommended selection (notebook section 9): drop seed_seed and same_subhalo.
Under the tree scheme that kept 59% of the catalog, took q = 1 from 20% to 1%,
and -- because it is not a mass cut -- kept 2082 mergers above z = 10, versus
1671 for the old host-resolution requirement and 5 for Kelley's symmetric
M > 1e6 Msun cut.  Re-measured on SM5_TNG with the BH-tracked `same_subhalo`,
the same selection keeps 71% of the catalog (20975 mergers), takes q = 1 to
1.3%, and keeps 3754 mergers above z = 10.

Be careful with particle-number cuts on top of that: they are redshift cuts in
disguise, because a high-z host has few particles no matter how real it is.  On
SM5_TNG the descendant-host cuts cost, from 29448 mergers with a resolved
descendant:

    --min-nstar     N kept     z_max     N(z > 10)
        (none)       29448     23.49        7023
            10       14326     14.02         388
           100        8035      9.97           0

So `--min-nstar 100` truncates the catalog at z ~ 10 outright.  The flag cuts
above remove the spurious seed mergers without paying that price.

Two deliberate improvements over the galaxy-merger file
-------------------------------------------------------
  * `time[:, 2]` is the *actual* BH merger scale factor, not the descendant
    snapshot's scale factor.  holodeck reads this as `scafa`.
  * `SubhaloBHMass[:, :2]` are the *actual* merging BH masses from the merger
    file, not the aggregate BH mass of the host subhalo.  holodeck reads these
    directly as the binary component masses.

Usage
-----
    python bh_merger_file_from_brahma.py <basePath> <savePath> [options]

    python bh_merger_file_from_brahma.py \
        /orange/lblecha/aklantbhowmick/GAS_BASED_SEED_MODEL_UNIFORM_RUNS/L12p5n512/AREPO/SM5_TNG/ \
        /orange/lblecha/pranavsatheesh/mbhb_evolution/mbhb_ecc_project/Data/ \
        --drop-seed-seed --drop-same-subhalo
"""

import argparse
import datetime
import glob
import os
from collections import defaultdict

import h5py
import numpy as np

# --- CGS constants (same values as holodeck.constants / astro_constants) ---
MSUN = 1.988409870698051e33   # [g]
KPC = 3.085677581491367e21    # [cm]
KMS = 1.0e5                   # [cm/s]
YR = 3.15576e7                # [s]

# --- AREPO particle types.  Use these instead of bare 4 / 5 when indexing the
#     per-particle-type axis of SubhaloMassType, SubhaloLenType, etc.
GAS, DARK_MATTER, STARS, BLACK_HOLES = 0, 1, 4, 5
N_PARTICLE_TYPES = 6
PART_NAMES = ['gas', 'dm', 'star', 'bh']
PART_TYPES = np.array([GAS, DARK_MATTER, STARS, BLACK_HOLES])

# --- the component axis of every (N, 3) / (N, 6, 3) output array ---
FIRST_PROGENITOR, NEXT_PROGENITOR, DESCENDANT = 0, 1, 2
N_COMPONENTS = 3

# --- how the host of a progenitor BH was resolved at snap_before, written out
#     as `prog_origin`.  Anything but ORIGIN_RESOLVED leaves that component's
#     subhalo at -1 and all of its catalog fields at zero.
ORIGIN_UNCLASSIFIED = 0     # merger falls outside the snapshot range
ORIGIN_RESOLVED = 1         # BH is in the snap_before map, inside a subhalo
ORIGIN_NO_SUBFIND_HOST = 2  # BH is in the snap_before map but in no subhalo
ORIGIN_SEEDED_IN_GAP = 3    # BH was seeded between snap_before and the merger
ORIGIN_ABSENT = 4           # BH is not in the snap_before map and has no
                            # seeding record -- effectively seeded in the gap
ORIGIN_NO_MAP = 5           # snap_before has no BH -> subhalo map at all
ORIGIN_NAMES = {ORIGIN_UNCLASSIFIED: 'outside snapshot range',
                ORIGIN_RESOLVED: 'resolved host at snap_before',
                ORIGIN_NO_SUBFIND_HOST: 'no Subfind host at snap_before',
                ORIGIN_SEEDED_IN_GAP: 'seeded inside the snapshot gap',
                ORIGIN_ABSENT: 'absent from snap_before, no seeding record',
                ORIGIN_NO_MAP: 'no BH -> subhalo map for snap_before'}

SUBHALO_FIELDS = [
    'SubhaloBHMass',
    'SubhaloBHMdot',
    'SubhaloHalfmassRadType',
    'SubhaloMassInRadType',
    'SubhaloMassType',
    'SubhaloVelDisp',
    'SubhaloLenType',
    'SubhaloMass',
]

# Subhalo fields with a per-particle-type axis; these come back as (N, 6, 3)
# rather than (N, 3).
SUBHALO_FIELDS_PER_PARTICLE_TYPE = {
    'SubhaloHalfmassRadType',
    'SubhaloMassInRadType',
    'SubhaloMassType',
    'SubhaloLenType',
}

# Per-BH-particle fields read from snapdir_<snap>/ PartType5 (opt-in; ~2 min for
# 33 snapshots because the snapshot chunks are large, though only PartType5 is
# read).
BH_PARTICLE_FIELDS = ['BH_Mdot', 'BH_MdotBondi', 'BH_MdotEddington',
                      'BH_Mass', 'BH_Density', 'BH_Progs', 'Time_Of_Seeding']

# AREPO mass/time code units: 1e10 Msun/h and 0.978 Gyr/h -> the h cancels in Mdot
MDOT_CODE_TO_MSUN_PER_YR = 1.0e10 / 0.978e9   # = 10.2249


# -----------------------------------------------------------------------------
# Simulation catalog I/O
# -----------------------------------------------------------------------------

def group_catalog_files(base_path, snapshot):
    """Sorted postprocessed group-catalog chunk files for one snapshot."""
    pattern = os.path.join(base_path, f'groups_{snapshot:03d}_postprocessed', '*.hdf5')
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"no postprocessed group catalog matching {pattern}")
    return sorted(files, key=lambda filename: int(filename.split('.')[-2]))


def snapshot_table(base_path):
    """Return (snapshot_numbers, redshifts, scale_factors) for the whole run."""
    directories = glob.glob(os.path.join(base_path, 'groups_*_postprocessed'))
    snapshot_numbers = sorted(int(os.path.basename(d).split('_')[1]) for d in directories)
    redshifts = np.empty(len(snapshot_numbers))
    for i, snapshot in enumerate(snapshot_numbers):
        with h5py.File(group_catalog_files(base_path, snapshot)[0], 'r') as catalog:
            redshifts[i] = catalog['Header'].attrs['Redshift']
    snapshot_numbers = np.array(snapshot_numbers, dtype=np.int64)
    # BRAHMA writes z=0 as ~2.2e-16; clean it up so a=1 exactly
    redshifts[np.abs(redshifts) < 1e-12] = 0.0
    return snapshot_numbers, redshifts, 1.0 / (1.0 + redshifts)


def load_header(base_path, snapshot):
    """Header attributes of one snapshot's postprocessed group catalog."""
    with h5py.File(group_catalog_files(base_path, snapshot)[0], 'r') as catalog:
        return dict(catalog['Header'].attrs)


def seed_mass_code(base_path, default=1e-5):
    """`SeedBlackHoleMass` in code units (1e10 Msun/h), from `parameters-usedvalues`.

    Every BH that has never accreted sits at exactly this mass, which is what makes
    the Kelley+2017 (sec 2.1) "spurious seed merger" population identifiable: a BH
    seeded in a transient or low-mass FoF over-density often merges before it can
    grow, so both components are still at M_seed and the pair has q = 1 by
    construction.
    """
    filename = os.path.join(base_path, 'parameters-usedvalues')
    if os.path.exists(filename):
        with open(filename) as parameter_file:
            for line in parameter_file:
                words = line.split()
                if len(words) >= 2 and words[0] == 'SeedBlackHoleMass':
                    return float(words[1])

    print(f"Warning: using default seed mass {default:g}")
    return default


def load_subhalos(base_path, snapshot, fields=SUBHALO_FIELDS):
    """Concatenate the requested Subhalo fields across all catalog chunks."""
    chunks = {field_name: [] for field_name in fields}
    for filename in group_catalog_files(base_path, snapshot):
        with h5py.File(filename, 'r') as catalog:
            if ('Subhalo' not in catalog or
                    catalog['Header'].attrs['Nsubgroups_ThisFile'] == 0):
                continue
            for field_name in fields:
                chunks[field_name].append(catalog['Subhalo'][field_name][:])
    return {field_name: (np.concatenate(values) if values else np.empty(0))
            for field_name, values in chunks.items()}


# -----------------------------------------------------------------------------
# BH catalog, particle, and lookup-table I/O
# -----------------------------------------------------------------------------

def load_bh_mergers(base_path):
    """
    Load the BH merger catalog, sorted by scale factor.

    By default it prefers the consolidated `blackhole_mergers.hdf5`
    but if it doesn't exist, it falls back to parsing the raw
    `blackhole_mergers/blackhole_mergers_*.txt` files
    (some runs only have those).

    Columns of the txt files are:
    FileID  ScaleFactor  BH_ID1  BH_Mass1  BH_ID2  BH_Mass2  Hsml1  Hsml2
    """
    hdf5_path = os.path.join(base_path, 'blackhole_mergers.hdf5')
    text_paths = sorted(
        glob.glob(os.path.join(base_path, 'blackhole_mergers', 'blackhole_mergers_*.txt')),
        key=lambda filename: int(filename.split('_')[-1].split('.')[0]))

    # The consolidated HDF5 can be STALE relative to the raw txt output (this is
    # the case for SM5_DFD_3_TNG, where the HDF5 stops at z~2 while the txt files
    # run to z~0).  Count the txt rows first and prefer whichever is complete.
    n_rows_text = 0
    for filename in text_paths:
        with open(filename) as merger_text:
            n_rows_text += sum(1 for _ in merger_text)

    use_hdf5 = os.path.exists(hdf5_path)
    if use_hdf5 and n_rows_text:
        with h5py.File(hdf5_path, 'r') as merger_file:
            n_rows_hdf5 = merger_file['ScaleFactor'].shape[0]
        if n_rows_text > n_rows_hdf5:
            print(f"  WARNING: blackhole_mergers.hdf5 has {n_rows_hdf5} rows but the raw "
                  f"blackhole_mergers/*.txt have {n_rows_text}.\n"
                  f"  The HDF5 is stale, so the text files are used instead.")
            use_hdf5 = False

    if use_hdf5:
        with h5py.File(hdf5_path, 'r') as merger_file:
            mergers = {name: merger_file[name][:] for name in merger_file.keys()}
        print(f"  loaded {len(mergers['ScaleFactor'])} BH mergers from "
              f"blackhole_mergers.hdf5")
    else:
        if not text_paths:
            raise FileNotFoundError(f"no BH merger data found under {base_path}")
        rows = np.concatenate([np.loadtxt(filename, ndmin=2) for filename in text_paths
                               if os.path.getsize(filename) > 0])
        mergers = {
            'FileID': rows[:, 0].astype(np.int64),
            'ScaleFactor': rows[:, 1],
            'BH_ID1': rows[:, 2].astype(np.int64),
            'BH_Mass1': rows[:, 3],
            'BH_ID2': rows[:, 4].astype(np.int64),
            'BH_Mass2': rows[:, 5],
            'BH_Hsml1': rows[:, 6],
            'BH_Hsml2': rows[:, 7],
        }
        print(f"  loaded {len(mergers['ScaleFactor'])} BH mergers from "
              f"{len(text_paths)} blackhole_mergers text files")

    time_order = np.argsort(mergers['ScaleFactor'], kind='stable')
    return {name: value[time_order] for name, value in mergers.items()}


def load_bh_subhalo_map(base_path, snapshot, subhalo_len_type=None):
    """
    Return BH ParticleIDs and their Subfind subhalo indices for one snapshot.

    The mapping is read from
    `bhdata_with_subhalos/snapshot_<snapshot>.npy`. The stored IDs and subhalo
    indices are float64, but both are exact integer values and are returned as
    int64 arrays.

    That file lists only BHs that sit inside a subhalo.  If it does not exist,
    the map is rebuilt from the group-ordered snapshot instead
    (bh_subhalo_map_from_group_order); that route also returns BHs with no
    Subfind host, with subhalo index -1.  If neither source is available, empty
    arrays are returned and a warning is printed.

    When `subhalo_len_type` is given, the BH counts are cross-checked against
    `SubhaloLenType[:, BLACK_HOLES]`.
    """
    map_path = os.path.join(base_path, 'bhdata_with_subhalos', f'snapshot_{snapshot}.npy')
    if os.path.exists(map_path):
        # row 0 holds the BH ParticleIDs, row 2 their Subfind subhalo indices
        stored_rows = np.load(map_path, allow_pickle=True)
        bh_ids = np.asarray(stored_rows[0]).astype(np.int64)
        subhalo_indices = np.asarray(stored_rows[2]).astype(np.int64)
    else:
        try:
            bh_ids, subhalo_indices = bh_subhalo_map_from_group_order(base_path, snapshot)
            print(f"    snap {snapshot}: no {os.path.basename(map_path)}, BH -> subhalo "
                  f"map rebuilt from snap-groupordered files")
        except FileNotFoundError as error:
            print(f"    WARNING snap {snapshot}: no BH -> subhalo map ({error}); "
                  f"every BH at this snapshot will be unresolved")
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if subhalo_len_type is not None and len(bh_ids):
        n_subhalos = subhalo_len_type.shape[0]
        counted = np.bincount(subhalo_indices[subhalo_indices >= 0],
                              minlength=n_subhalos)[:n_subhalos]
        expected_counts = subhalo_len_type[:, BLACK_HOLES]
        if not np.array_equal(counted, expected_counts):
            n_disagree = int((counted != expected_counts).sum())
            print(f"    WARNING snap {snapshot}: BH->subhalo map disagrees with "
                  f"SubhaloLenType[:,5] for {n_disagree} subhalos")

    return bh_ids, subhalo_indices


def bh_subhalo_map_from_group_order(base_path, snapshot):
    """
    BH ParticleIDs and Subfind subhalo indices, found from the group-ordered
    snapshot rather than `bhdata_with_subhalos/`.

    `snapdir_<snap>/snap-groupordered_<snap>.*.hdf5` stores particles sorted by
    FoF group. Within a group, the particles are stored by subhalo order,
    followed by the group's 'fuzz' particles that belong to no subhalo.

    BH ParticleIDs are read from every group-ordered snapshot chunk, then each
    group is walked in storage order to assign its BHs to their subhalos (or
    -1, for fuzz).
    """
    pattern = os.path.join(base_path, f'snapdir_{snapshot:03d}',
                           f'snap-groupordered_{snapshot:03d}.*.hdf5')
    chunk_files = sorted(glob.glob(pattern),
                         key=lambda filename: int(filename.split('.')[-2]))
    if not chunk_files:
        raise FileNotFoundError(f"no group-ordered snapshot matching {pattern}")

    with h5py.File(chunk_files[0], 'r') as chunk:
        header = chunk['Header'].attrs
        n_bh_expected = (int(header['NumPart_Total'][BLACK_HOLES]) +
                         (int(header['NumPart_Total_HighWord'][BLACK_HOLES]) << 32))

    ids_by_chunk = []
    for chunk_file in chunk_files:
        with h5py.File(chunk_file, 'r') as chunk:
            if 'PartType5' in chunk:
                ids_by_chunk.append(chunk['PartType5']['ParticleIDs'][:].astype(np.int64))
    bh_ids = np.concatenate(ids_by_chunk) if ids_by_chunk else np.empty(0, dtype=np.int64)
    if len(bh_ids) != n_bh_expected:
        raise ValueError(f"snap {snapshot}: read {len(bh_ids)} BHs from {pattern}, "
                         f"header says {n_bh_expected}")

    bh_count_chunks, first_subhalo_chunks, subhalo_count_chunks = [], [], []
    for filename in group_catalog_files(base_path, snapshot):
        with h5py.File(filename, 'r') as catalog:
            if catalog['Header'].attrs['Ngroups_ThisFile'] == 0:
                continue
            bh_count_chunks.append(catalog['Group']['GroupLenType'][:, BLACK_HOLES])
            first_subhalo_chunks.append(catalog['Group']['GroupFirstSub'][:])
            subhalo_count_chunks.append(catalog['Group']['GroupNsubs'][:])
    subhalo_indices = np.full(len(bh_ids), -1, dtype=np.int64)
    if not bh_count_chunks:
        return bh_ids, subhalo_indices
    bh_count_of_group = np.concatenate(bh_count_chunks).astype(np.int64)
    first_subhalo_of_group = np.concatenate(first_subhalo_chunks).astype(np.int64)
    subhalo_count_of_group = np.concatenate(subhalo_count_chunks).astype(np.int64)
    bh_count_of_subhalo = load_subhalos(base_path, snapshot, ['SubhaloLenType'])[
        'SubhaloLenType'][:, BLACK_HOLES].astype(np.int64)
    if bh_count_of_group.sum() > len(bh_ids):
        raise ValueError(f"snap {snapshot}: groups hold {bh_count_of_group.sum()} BHs but "
                         f"the snapshot has only {len(bh_ids)}")

    # Walk the snapshot in the order in which it is stored.  Each group's BHs
    # begin with the BHs in its subhalos; any remaining BHs are group "fuzz"
    # and keep the value -1 assigned above.
    group_start = 0
    next_subhalo = 0
    for group_index, (group_bh_count, first_subhalo, subhalo_count) in enumerate(
            zip(bh_count_of_group, first_subhalo_of_group, subhalo_count_of_group)):
        if subhalo_count and first_subhalo != next_subhalo:
            raise ValueError(f"snap {snapshot}: group {group_index} starts at subhalo "
                             f"{first_subhalo}, expected {next_subhalo}")
        if next_subhalo + subhalo_count > len(bh_count_of_subhalo):
            raise ValueError(f"snap {snapshot}: groups reference more subhalos than the "
                             f"catalog contains")

        bh_row = group_start
        for subhalo_index in range(next_subhalo, next_subhalo + subhalo_count):
            next_bh_row = bh_row + bh_count_of_subhalo[subhalo_index]
            if next_bh_row > group_start + group_bh_count:
                raise ValueError(f"snap {snapshot}: subhalo BH counts exceed the BH "
                                 f"count of group {group_index}")
            subhalo_indices[bh_row:next_bh_row] = subhalo_index
            bh_row = next_bh_row

        next_subhalo += subhalo_count
        group_start += group_bh_count

    if next_subhalo != len(bh_count_of_subhalo):
        raise ValueError(f"snap {snapshot}: groups reference {next_subhalo} subhalos but "
                         f"the catalog contains {len(bh_count_of_subhalo)}")
    return bh_ids, subhalo_indices


def load_bh_seeding_times(base_path):
    """Return the earliest recorded seeding scale factor for each BH ParticleID."""
    seeding_files = glob.glob(os.path.join(
        base_path, 'blackhole_seeding', 'blackhole_seeding_*.txt'))
    seeding_scale_factor = {}
    for filename in seeding_files:
        if os.path.getsize(filename) == 0:
            continue
        for scale_factor, particle_id in np.loadtxt(
                filename, usecols=(1, 2), ndmin=2):
            particle_id = int(particle_id)
            scale_factor = float(scale_factor)
            previous = seeding_scale_factor.get(particle_id, np.inf)
            seeding_scale_factor[particle_id] = min(previous, scale_factor)
    return seeding_scale_factor


def load_bh_particles(base_path, snapshot, fields=BH_PARTICLE_FIELDS):
    """Load selected BH particle fields from one snapshot.

    The data are read from the PartType5 group in each snapshot chunk.
    Note that each snapshot file is split into multiple chunks.
    `fields` may name any PartType5 dataset, including `Coordinates`.

    This includes BHs that Subfind did not assign to a subhalo.
    """
    file_pattern = os.path.join(base_path, f'snapdir_{snapshot:03d}',
                                f'snap_{snapshot:03d}.*.hdf5')
    chunk_files = sorted(glob.glob(file_pattern),
                         key=lambda filename: int(filename.split('.')[-2]))

    particle_ids_by_chunk = []
    field_values_by_chunk = {field_name: [] for field_name in fields}
    for chunk_file in chunk_files:
        with h5py.File(chunk_file, 'r') as chunk:
            if 'PartType5' not in chunk:
                continue
            bh_data = chunk['PartType5']
            particle_ids_by_chunk.append(bh_data['ParticleIDs'][:].astype(np.int64))
            for field_name in fields:
                field_values_by_chunk[field_name].append(bh_data[field_name][:])

    if not particle_ids_by_chunk:
        return (np.empty(0, dtype=np.int64),
                {field_name: np.empty(0) for field_name in fields})
    return (np.concatenate(particle_ids_by_chunk),
            {field_name: np.concatenate(values)
             for field_name, values in field_values_by_chunk.items()})


def match_particle_ids(catalog_ids, wanted_ids):
    """Row of `catalog_ids` holding each of `wanted_ids`; -1 where it is absent.

    `catalog_ids` need not be sorted.  Used wherever a per-merger BH ParticleID
    has to be found in a snapshot's PartType5 arrays.
    """
    wanted_ids = np.asarray(wanted_ids)
    row = np.full(wanted_ids.shape, -1, dtype=np.int64)
    if len(catalog_ids) == 0:
        return row
    order = np.argsort(catalog_ids)
    sorted_ids = catalog_ids[order]
    slot = np.clip(np.searchsorted(sorted_ids, wanted_ids), 0, len(sorted_ids) - 1)
    found = sorted_ids[slot] == wanted_ids
    row[found] = order[slot[found]]
    return row


def build_bh_to_subhalo_maps(base_path, snapshot_numbers, validate=True):
    """
    Maps each BH ParticleID to the Subfind subhalo it lives in, for every snapshot.
    Keyed by the *index* into `snapshot_numbers`, so it lines up with the
    index_before / index_after that `bracket_mergers` returns.
    """
    print("  building BH -> subhalo lookup tables ...")
    bh_to_subhalo = {}
    for index, snapshot in enumerate(snapshot_numbers):
        subhalo_lentype = None
        if validate:
            subhalo_lentype = load_subhalos(base_path, snapshot,
                                            ['SubhaloLenType'])['SubhaloLenType']
        bh_ids, subhalo_index = load_bh_subhalo_map(base_path, snapshot,
                                                    subhalo_len_type=subhalo_lentype)
        bh_to_subhalo[index] = dict(zip(bh_ids.tolist(), subhalo_index.tolist()))
    n_entries = sum(len(snapshot_map) for snapshot_map in bh_to_subhalo.values())
    print(f"  ... done ({n_entries} BH entries over {len(snapshot_numbers)} snapshots)")
    return bh_to_subhalo


# -----------------------------------------------------------------------------
# Merger bracketing, chain finding, and host assignment
# -----------------------------------------------------------------------------

def bracket_mergers(merger_scale_factor, snapshot_scale_factor):
    """Snapshot indices either side of every merger.

    Returns
    -------
    index_before : (N,) int   last snapshot strictly BEFORE the merger
    index_after  : (N,) int   first snapshot AT OR AFTER the merger
    inside_range : (N,) bool  False for mergers outside the snapshot range
    """
    index_before = np.searchsorted(snapshot_scale_factor, merger_scale_factor,
                                   side='left') - 1
    index_after = index_before + 1
    inside_range = (index_before >= 0) & (index_after < len(snapshot_scale_factor))
    if not inside_range.all():
        print(f"  {int((~inside_range).sum())} mergers fall outside the snapshot "
              f"range and these are dropped")
    return index_before, index_after, inside_range


def find_bh_merger_chains(mergers, index_after, inside_range=None):
    """
    Group BH mergers that share a BH particle inside one inter-snapshot gap.

    A "chain" is a run of merger events linked by a shared BH, all happening
    between the same pair of snapshots -- e.g. A eats B, then C eats A, before
    the next snapshot is written.  A chain of n mergers involves n+1 BHs that all
    end up as a single BH, so `chain_size > 1` marks a multi-BH (triple or
    higher) interaction candidate.

    Parameters
    ----------
    mergers      : dict with 'BH_ID1', 'BH_ID2', 'ScaleFactor' (load_bh_mergers)
    index_after  : (N,) int   snapshot index of each merger's snap_after
    inside_range : (N,) bool  mergers to consider (default: all)

    Returns
    -------
    dict of (N,) arrays:
        chain_id     id of the chain each merger belongs to (-1 where skipped)
        chain_size   number of merger events in that chain (BHs = size + 1)
        chain_rank   0-based position of this merger in its chain, in time order
        remnant_bh   ParticleID of the BH left standing at the end of the chain
        is_multiple  True where chain_size > 1  (triple-interaction candidates)
    """
    surviving_bh = mergers['BH_ID1']
    swallowed_bh = mergers['BH_ID2']
    merger_scale_factor = mergers['ScaleFactor']
    n_mergers = len(surviving_bh)
    if inside_range is None:
        inside_range = np.ones(n_mergers, dtype=bool)
    selected_rows = np.flatnonzero(inside_range)

    # 1. Record who swallowed each BH within each snapshot gap.
    # Each swallowed BH is assumed to appear only once in a gap.
    survivor_of_swallowed = defaultdict(dict)
    for row in selected_rows:
        gap_index = int(index_after[row])
        survivor_of_swallowed[gap_index][int(swallowed_bh[row])] = int(surviving_bh[row])

    # 2. Find each merger's final BH, then group by (snapshot gap, final BH).
    remnant_bh = np.full(n_mergers, -1, dtype=np.int64)
    rows_of_chain = defaultdict(list)
    for row in selected_rows:
        gap_index = int(index_after[row])
        survivor_of = survivor_of_swallowed[gap_index]
        bh_id = int(surviving_bh[row])

        visited = set()  # Avoid an infinite loop if the input contains a cycle.
        while bh_id in survivor_of and bh_id not in visited:
            visited.add(bh_id)
            bh_id = survivor_of[bh_id]

        remnant_bh[row] = bh_id
        rows_of_chain[(gap_index, bh_id)].append(row)

    # 3. Give each merger its chain ID, chain size, and position in time.
    chain_id = np.full(n_mergers, -1, dtype=np.int64)
    chain_size = np.zeros(n_mergers, dtype=np.int64)
    chain_rank = np.full(n_mergers, -1, dtype=np.int64)

    for new_chain_id, rows in enumerate(rows_of_chain.values()):
        rows = sorted(rows, key=lambda row: merger_scale_factor[row])
        chain_id[rows] = new_chain_id
        chain_size[rows] = len(rows)
        chain_rank[rows] = np.arange(len(rows))

    return {
        'chain_id': chain_id,
        'chain_size': chain_size,
        'chain_rank': chain_rank,
        'remnant_bh': remnant_bh,
        'is_multiple': chain_size > 1,
    }


def find_descendant_subhalos(mergers, snapshot_numbers, index_after,
                             inside_range, chains, bh_to_subhalo):
    """
    Post-merger host subhalo of every BH merger, following chain mergers.

    The remnant is looked up at snap_after using the BH that survives to the
    *end of the chain*, not the nominal BH_ID1 of that one merger -- BH_ID1 is
    frequently swallowed again before snap_after is written, in which case its
    particle no longer exists.  Every merger in a chain therefore shares one
    descendant subhalo: the galaxy the whole multi-BH interaction happens in.

    Returns
    -------
    descendant_snapshot : (N,) int64  snapshot number, -1 if unresolved
    descendant_subhalo  : (N,) int64  Subfind index,   -1 if unresolved
    """
    n_mergers = len(mergers['ScaleFactor'])
    remnant_bh = chains['remnant_bh']
    descendant_snapshot = np.full(n_mergers, -1, dtype=np.int64)
    descendant_subhalo = np.full(n_mergers, -1, dtype=np.int64)

    for row in range(n_mergers):
        if not inside_range[row] or remnant_bh[row] < 0:
            continue
        after_index = int(index_after[row])
        subhalo = bh_to_subhalo[after_index].get(int(remnant_bh[row]), -1)
        if subhalo < 0:
            continue
        descendant_snapshot[row] = snapshot_numbers[after_index]
        descendant_subhalo[row] = subhalo

    n_resolved = int((descendant_subhalo >= 0).sum())
    n_chains = len(np.unique(chains['chain_id'][chains['is_multiple']]))
    print(f"  descendant host resolved for {n_resolved} / {n_mergers} mergers "
          f"({n_resolved / n_mergers:.1%})")
    print(f"  {int(chains['is_multiple'].sum())} mergers sit in multi-BH chains "
          f"({n_chains} chains)")
    return descendant_snapshot, descendant_subhalo


def find_bh_progenitor_subhalos(base_path, mergers, snapshot_numbers,
                                snapshot_scale_factor, index_before,
                                inside_range, bh_to_subhalo):
    """
    Pre-merger host subhalo of each merging BH, by tracking the BH particles.
    Both BHs are looked up by ParticleID in the BH -> Subfind map of
    snap_before, the last snapshot written before the merger:

        index 0 = subhalo hosting BH_ID1 at snap_before
        index 1 = subhalo hosting BH_ID2 at snap_before

    A BH is unresolved here when it has no Subfind host at snap_before, or when
    it did not yet exist. BRAHMA seeds BHs continuously, so a BH seeded between
    snap_before and the merger has no host to find.  Those rows are flagged via
    `progenitor_origin` rather than filled in from elsewhere -- see the
    ORIGIN_* constants at the top of this module.  Seeding times come from
    `blackhole_seeding/*.txt`; where those files are missing, a BH that is
    absent from the snap_before map is flagged ORIGIN_ABSENT instead, which is
    the same population reached by a different route.

    Returns
    -------
    progenitor_snapshot     : (N, 2) int64  snapshot number, -1 if unresolved
    progenitor_subhalo      : (N, 2) int64  Subfind index,   -1 if unresolved
    progenitor_origin       : (N, 2) int8   ORIGIN_* code per component
    progenitor_seeded_in_gap: (N, 2) bool   BH did not exist at snap_before
    """
    n_mergers = len(mergers['ScaleFactor'])
    progenitor_snapshot = np.full((n_mergers, 2), -1, dtype=np.int64)
    progenitor_subhalo = np.full((n_mergers, 2), -1, dtype=np.int64)
    progenitor_origin = np.full((n_mergers, 2), ORIGIN_UNCLASSIFIED, dtype=np.int8)

    seeding_scale_factor = load_bh_seeding_times(base_path)
    if not seeding_scale_factor:
        print("  NOTE: no blackhole_seeding/*.txt files found. Therefore the BHs "
              "that did not exist at snap_before will be flagged as ORIGIN_ABSENT "
              "instead of ORIGIN_SEEDED_IN_GAP.")

    component_bh_id = np.stack([mergers['BH_ID1'], mergers['BH_ID2']], axis=-1)
    for row in np.where(inside_range)[0]:
        before_index = int(index_before[row])
        subhalo_map = bh_to_subhalo[before_index]
        before_scale_factor = snapshot_scale_factor[before_index]
        merger_scale_factor = mergers['ScaleFactor'][row]

        if not subhalo_map:
            progenitor_origin[row] = ORIGIN_NO_MAP
            continue

        for component in range(2):
            bh_id = int(component_bh_id[row, component])

            # Seeded inside the gap -> it has no host at snap_before because it
            # did not exist yet.  Checked before the map lookup so that a BH
            # with no seeding record is not mistaken for one.
            seed_scale_factor = seeding_scale_factor.get(bh_id)
            if (seed_scale_factor is not None and
                    before_scale_factor < seed_scale_factor <= merger_scale_factor):
                progenitor_origin[row, component] = ORIGIN_SEEDED_IN_GAP
                continue

            if bh_id not in subhalo_map:
                progenitor_origin[row, component] = ORIGIN_ABSENT
                continue

            subhalo = subhalo_map[bh_id]
            if subhalo < 0:
                progenitor_origin[row, component] = ORIGIN_NO_SUBFIND_HOST
                continue

            progenitor_origin[row, component] = ORIGIN_RESOLVED
            progenitor_snapshot[row, component] = snapshot_numbers[before_index]
            progenitor_subhalo[row, component] = subhalo

    progenitor_seeded_in_gap = np.isin(progenitor_origin,
                                       (ORIGIN_SEEDED_IN_GAP, ORIGIN_ABSENT))

    n_inside = max(int(inside_range.sum()), 1)
    for component, label in enumerate(('BH_ID1 (primary)  ', 'BH_ID2 (secondary)')):
        n_resolved = int((progenitor_origin[:, component] == ORIGIN_RESOLVED).sum())
        print(f"  {label} host resolved : {n_resolved} / {n_inside} "
              f"({n_resolved / n_inside:.1%})")
        for code in (ORIGIN_SEEDED_IN_GAP, ORIGIN_ABSENT,
                     ORIGIN_NO_SUBFIND_HOST, ORIGIN_NO_MAP):
            n_code = int((progenitor_origin[:, component] == code).sum())
            if n_code:
                print(f"      {n_code:6d}  {ORIGIN_NAMES[code]}")
    n_both = int((progenitor_subhalo >= 0).all(axis=1).sum())
    n_either_seeded = int(progenitor_seeded_in_gap.any(axis=1).sum())
    print(f"  both progenitor hosts resolved : {n_both} / {n_inside} "
          f"({n_both / n_inside:.1%})")
    print(f"  at least one BH seeded in the gap : {n_either_seeded} / {n_inside} "
          f"({n_either_seeded / n_inside:.1%})   <- flagged, not filled in")
    return (progenitor_snapshot, progenitor_subhalo, progenitor_origin,
            progenitor_seeded_in_gap)


def find_tree_progenitor_subhalos(base_path, descendant_snapshot, descendant_subhalo):
    """
    Walk the SubLink tree back from each descendant subhalo to its progenitors.

    This is the older progenitor scheme, kept behind `progenitor_scheme='tree'`.
    It takes the descendant's FirstProgenitor and that node's NextProgenitor, so
    it always has a host to offer, at the cost of those hosts being whichever
    galaxies the tree says merged rather than the galaxies the two BHs were
    actually in.

    A missing NextProgenitor is not a failure -- it means the descendant subhalo
    had only one progenitor, i.e. a BH merger with no accompanying galaxy merger.

    Returns (N, 2) arrays [FirstProgenitor, NextProgenitor]:
        progenitor_snapshot, progenitor_subhalo   -1 where the tree has none
    """
    tree_file = os.path.join(base_path, 'postprocessing', 'tree_extended.hdf5')
    if not os.path.exists(tree_file):
        raise FileNotFoundError(f"no SubLink tree at {tree_file}")
    with h5py.File(tree_file, 'r') as tree:
        node_snapshot = tree['SnapNum'][:]
        node_subfind_id = tree['SubfindID'][:]
        node_first_progenitor = tree['FirstProgenitorID'][:]
        node_next_progenitor = tree['NextProgenitorID'][:]
        node_subhalo_id = tree['SubhaloID'][:]
    print(f"  SubLink tree: {len(node_subhalo_id)} nodes")

    # SubLink links nodes by SubhaloID, but we start from (snapshot, SubfindID),
    # so we need a lookup for each.
    row_of_subhalo_id = {int(subhalo_id): row
                         for row, subhalo_id in enumerate(node_subhalo_id)}
    row_of_snapshot_subfind = {(int(snapshot), int(subfind_id)): row
                               for row, (snapshot, subfind_id)
                               in enumerate(zip(node_snapshot, node_subfind_id))}

    n_mergers = len(descendant_subhalo)
    progenitor_snapshot = np.full((n_mergers, 2), -1, dtype=np.int64)
    progenitor_subhalo = np.full((n_mergers, 2), -1, dtype=np.int64)

    n_missing_from_tree = 0
    for row in range(n_mergers):
        if descendant_subhalo[row] < 0:
            continue
        descendant_row = row_of_snapshot_subfind.get(
            (int(descendant_snapshot[row]), int(descendant_subhalo[row])))
        if descendant_row is None:
            n_missing_from_tree += 1
            continue

        # first progenitor = the main branch the descendant grew out of
        first_row = row_of_subhalo_id.get(int(node_first_progenitor[descendant_row]))
        if first_row is None:
            continue
        progenitor_snapshot[row, FIRST_PROGENITOR] = node_snapshot[first_row]
        progenitor_subhalo[row, FIRST_PROGENITOR] = node_subfind_id[first_row]

        # next progenitor = the subhalo that merged into it (absent if none did)
        next_row = row_of_subhalo_id.get(int(node_next_progenitor[first_row]))
        if next_row is not None:
            progenitor_snapshot[row, NEXT_PROGENITOR] = node_snapshot[next_row]
            progenitor_subhalo[row, NEXT_PROGENITOR] = node_subfind_id[next_row]

    n_have = max(int((descendant_subhalo >= 0).sum()), 1)
    n_first = int((progenitor_subhalo[:, FIRST_PROGENITOR] >= 0).sum())
    n_next = int((progenitor_subhalo[:, NEXT_PROGENITOR] >= 0).sum())
    print(f"  descendants not in tree : {n_missing_from_tree}")
    print(f"  FirstProgenitor found   : {n_first} / {n_have} ({n_first / n_have:.1%})")
    print(f"  NextProgenitor found    : {n_next} / {n_have} ({n_next / n_have:.1%})"
          f"   <- these are real subhalo mergers")
    return progenitor_snapshot, progenitor_subhalo


def classify_chain_secondaries(inside_range, chains, progenitor_subhalo,
                               progenitor_origin):
    """Chain diagnostics for the incoming BH of every merger.

    `find_bh_progenitor_subhalos` has already resolved both BHs at snap_before,
    so this only re-expresses component 1 (the incoming BH, BH_ID2) in the
    older ``secondary_origin`` coding and prints the breakdown over chains:

        0 = not classified or outside the snapshot range
        1 = same subhalo as the surviving BH at snap_before
        2 = different subhalo from the surviving BH at snap_before
        3 = incoming BH has no Subfind host at snap_before
        4 = incoming BH was seeded (or simply absent) inside the snapshot gap
    """
    surviving_subhalo = progenitor_subhalo[:, FIRST_PROGENITOR]
    incoming_subhalo = progenitor_subhalo[:, NEXT_PROGENITOR]
    incoming_origin = progenitor_origin[:, NEXT_PROGENITOR]

    secondary_seeded_in_gap = np.isin(incoming_origin,
                                      (ORIGIN_SEEDED_IN_GAP, ORIGIN_ABSENT))
    secondary_no_subfind_host = incoming_origin == ORIGIN_NO_SUBFIND_HOST
    secondary_different_subhalo = ((incoming_origin == ORIGIN_RESOLVED) &
                                   (incoming_subhalo != surviving_subhalo))

    secondary_origin = np.zeros(len(inside_range), dtype=np.int8)
    secondary_origin[incoming_origin == ORIGIN_RESOLVED] = 1
    secondary_origin[secondary_different_subhalo] = 2
    secondary_origin[secondary_no_subfind_host] = 3
    secondary_origin[secondary_seeded_in_gap] = 4
    secondary_origin[~inside_range] = 0

    chain_event = chains['is_multiple'] & inside_range
    n_chain_events = int(chain_event.sum())
    n_seeded = int((chain_event & secondary_seeded_in_gap).sum())
    n_different = int((chain_event & secondary_different_subhalo).sum())
    n_no_subfind = int((chain_event & secondary_no_subfind_host).sum())
    denominator = max(n_chain_events, 1)
    print(f"  chain secondary seeded in snapshot gap : {n_seeded} / {n_chain_events} "
          f"({n_seeded / denominator:.1%})")
    print(f"  chain secondary in different subhalo   : {n_different} / {n_chain_events} "
          f"({n_different / denominator:.1%})")
    print(f"  chain secondary without Subfind host   : {n_no_subfind} / {n_chain_events} "
          f"({n_no_subfind / denominator:.1%})")

    chains['secondary_origin'] = secondary_origin
    chains['secondary_seeded_in_gap'] = secondary_seeded_in_gap
    chains['secondary_different_subhalo'] = secondary_different_subhalo
    chains['secondary_no_subfind_host'] = secondary_no_subfind_host
    return chains


def assign_subhalo_hosts(base_path, mergers, snapshot_numbers,
                         snapshot_scale_factor, validate=True,
                         progenitor_scheme='bh_track'):
    """
    Host subhalo of all three components of every BH merger.

    With the default ``progenitor_scheme='bh_track'``:

        index 0 = subhalo hosting BH_ID1 at snap_before
        index 1 = subhalo hosting BH_ID2 at snap_before
        index 2 = descendant subhalo of the end-of-chain BH at snap_after

    The descendant is found by following the chain of
    mergers inside the snapshot gap to the BH left standing.

    With ``progenitor_scheme='tree'`` indices 0 and 1 are instead the
    descendant's FirstProgenitor and NextProgenitor in the SubLink tree.

    The per-component progenitor classification is computed under both schemes
    and returned in `chains['progenitor_origin']` (ORIGIN_* codes) and
    `chains['progenitor_seeded_in_gap']`.

    Returns (host_snapshot, host_subhalo, chains), the first two (N, 3) int64
    with -1 where unresolved.
    """
    if progenitor_scheme not in ('bh_track', 'tree'):
        raise ValueError(f"unknown progenitor_scheme {progenitor_scheme!r}; "
                         f"expected 'bh_track' or 'tree'")

    index_before, index_after, inside_range = bracket_mergers(
        mergers['ScaleFactor'], snapshot_scale_factor)

    chains = find_bh_merger_chains(mergers, index_after, inside_range=inside_range)

    bh_to_subhalo = build_bh_to_subhalo_maps(base_path, snapshot_numbers,
                                             validate=validate)

    print("---Finding the descendant hosts by tracking the BH merger chains ---")
    descendant_snapshot, descendant_subhalo = find_descendant_subhalos(
        mergers, snapshot_numbers, index_after, inside_range, chains, bh_to_subhalo)

    print("  --- BH-tracked progenitor hosts ---")
    (bh_progenitor_snapshot, bh_progenitor_subhalo,
     progenitor_origin, progenitor_seeded_in_gap) = find_bh_progenitor_subhalos(
        base_path, mergers, snapshot_numbers, snapshot_scale_factor,
        index_before, inside_range, bh_to_subhalo)

    chains['progenitor_origin'] = progenitor_origin
    chains['progenitor_seeded_in_gap'] = progenitor_seeded_in_gap

    chains = classify_chain_secondaries(inside_range, chains,
                                        bh_progenitor_subhalo, progenitor_origin)

    if progenitor_scheme == 'tree':
        print("  --- SubLink-tree progenitor hosts ---")
        progenitor_snapshot, progenitor_subhalo = find_tree_progenitor_subhalos(
            base_path, descendant_snapshot, descendant_subhalo)
    else:
        progenitor_snapshot = bh_progenitor_snapshot
        progenitor_subhalo = bh_progenitor_subhalo

    host_snapshot = np.concatenate([progenitor_snapshot,
                                    descendant_snapshot[:, None]], axis=1)
    host_subhalo = np.concatenate([progenitor_subhalo,
                                   descendant_subhalo[:, None]], axis=1)
    return host_snapshot, host_subhalo, chains


def flag_seeding_artefacts(base_path, mergers, host_subhalo, host_snapshot,
                           progenitor_scheme='bh_track'):
    """The two post-hoc selection flags (Kelley+2017 sec 2.1; notebook sec 8-9).

    Returns
    -------
    seed_mass         float      SeedBlackHoleMass in code units
    at_seed_mass      (N, 2) bool  this component (BH1, BH2) never accreted
    is_seed_seed      (N,) bool  BOTH components still at the seeding mass
    no_galaxy_merger  (N,) bool  no subhalo merger accompanied the BH merger.
                                 Written to file as `same_subhalo`.

    What `no_galaxy_merger` means depends on where the progenitors came from:

      'bh_track'  the two BHs were already sitting in ONE subhalo at
                  snap_before -- the flag is then literally what its output name
                  says.  It is False, not True, where either BH is unresolved:
                  a BH seeded inside the gap tells us nothing about whether the
                  galaxies merged, so those rows are left unflagged and are
                  identifiable through `prog_origin` instead.
      'tree'      the descendant has no NextProgenitor in the SubLink tree, so
                  only one galaxy fed it.
    """
    seed_mass = seed_mass_code(base_path)
    component_mass = np.stack([mergers['BH_Mass1'], mergers['BH_Mass2']], axis=-1)
    at_seed_mass = component_mass < 1.01 * seed_mass
    is_seed_seed = at_seed_mass.all(axis=1)

    if progenitor_scheme == 'bh_track':
        both_resolved = ((host_subhalo[:, FIRST_PROGENITOR] >= 0) &
                         (host_subhalo[:, NEXT_PROGENITOR] >= 0))
        no_galaxy_merger = (both_resolved &
                            (host_subhalo[:, FIRST_PROGENITOR] ==
                             host_subhalo[:, NEXT_PROGENITOR]) &
                            (host_snapshot[:, FIRST_PROGENITOR] ==
                             host_snapshot[:, NEXT_PROGENITOR]))
    else:
        no_galaxy_merger = ((host_subhalo[:, DESCENDANT] >= 0) &
                            (host_subhalo[:, NEXT_PROGENITOR] < 0))
    return seed_mass, at_seed_mass, is_seed_seed, no_galaxy_merger


# -----------------------------------------------------------------------------
# Output-property collection
# -----------------------------------------------------------------------------

def gather_subhalo_properties(base_path, host_snapshot, host_subhalo,
                              fields=SUBHALO_FIELDS, quiet=False):
    """Subhalo catalog fields for every (merger, component) entry.

    Scalar fields come back as (N, 3); per-particle-type fields as (N, 6, 3).
    Entries with an unresolved host stay at zero.
    """
    n_mergers = host_snapshot.shape[0]
    gathered = {}
    for field_name in fields:
        if field_name in SUBHALO_FIELDS_PER_PARTICLE_TYPE:
            dtype = np.int64 if field_name == 'SubhaloLenType' else float
            gathered[field_name] = np.zeros(
                (n_mergers, N_PARTICLE_TYPES, N_COMPONENTS), dtype=dtype)
        else:
            gathered[field_name] = np.zeros((n_mergers, N_COMPONENTS))

    for snapshot in np.unique(host_snapshot[host_snapshot >= 0]):
        catalog = load_subhalos(base_path, int(snapshot), fields)
        for component in range(N_COMPONENTS):
            rows = ((host_snapshot[:, component] == snapshot) &
                    (host_subhalo[:, component] >= 0))
            if not rows.any():
                continue
            subhalo_index = host_subhalo[rows, component]
            for field_name in fields:
                values = catalog[field_name][subhalo_index]
                if field_name in SUBHALO_FIELDS_PER_PARTICLE_TYPE:
                    gathered[field_name][rows, :, component] = values
                else:
                    gathered[field_name][rows, component] = values
        if not quiet:
            print(f"    gathered snapshot {int(snapshot):03d}")
    return gathered


def gather_bh_particle_properties(base_path, host_snapshot, bh_ids,
                                  fields=BH_PARTICLE_FIELDS):
    """Per-BH PartType5 fields for every (merger, component) entry -> (N, 3).

    `bh_ids` is (N, 3): the BH ParticleID relevant to each component, i.e.
    (BH_ID1, BH_ID2, remnant BH).  Entries with no match (BH not yet seeded, or
    absent from that snapshot) stay NaN.
    """
    n_mergers = host_snapshot.shape[0]
    gathered = {field_name: np.full((n_mergers, N_COMPONENTS), np.nan)
                for field_name in fields}
    for snapshot in np.unique(host_snapshot[host_snapshot >= 0]):
        particle_ids, values = load_bh_particles(base_path, int(snapshot), fields)
        if len(particle_ids) == 0:
            continue
        for component in range(N_COMPONENTS):
            rows = np.where(host_snapshot[:, component] == snapshot)[0]
            if rows.size == 0:
                continue
            source_row = match_particle_ids(particle_ids, bh_ids[rows, component])
            found = source_row >= 0
            for field_name in fields:
                gathered[field_name][rows[found], component] = \
                    values[field_name][source_row[found]]
        print(f"    read PartType5 for snapshot {int(snapshot):03d}")
    return gathered


def bh_pair_separation(base_path, host_snapshot, bh_ids, box_size_ckpc,
                       component_scale_factor, hubble):
    """Physical BH-BH separation of the two progenitors [cm], at the
    FirstProgenitor snapshot.

    Read from PartType5/Coordinates, with periodic wrapping.  NaN where either
    BH is absent from that snapshot.
    """
    separation = np.full(host_snapshot.shape[0], np.nan)
    first_progenitor_snapshot = host_snapshot[:, FIRST_PROGENITOR]
    for snapshot in np.unique(first_progenitor_snapshot[first_progenitor_snapshot >= 0]):
        rows = np.where(first_progenitor_snapshot == snapshot)[0]
        particle_ids, values = load_bh_particles(base_path, int(snapshot), ['Coordinates'])
        if len(particle_ids) == 0:
            continue
        position = values['Coordinates']
        row_of_bh1 = match_particle_ids(particle_ids, bh_ids[rows, FIRST_PROGENITOR])
        row_of_bh2 = match_particle_ids(particle_ids, bh_ids[rows, NEXT_PROGENITOR])
        found = (row_of_bh1 >= 0) & (row_of_bh2 >= 0)
        offset = position[row_of_bh1[found]] - position[row_of_bh2[found]]
        offset -= box_size_ckpc * np.round(offset / box_size_ckpc)   # periodic box
        # ckpc/h -> physical cm
        to_physical = component_scale_factor[rows[found], FIRST_PROGENITOR] / hubble
        separation[rows[found]] = np.linalg.norm(offset, axis=1) * to_physical * KPC
    return separation


# -----------------------------------------------------------------------------
# File construction and output schemas
# -----------------------------------------------------------------------------

def build_bh_merger_file(base_path, save_path, outname=None,
                         min_nstar=0, min_ndm=0, min_ngas=0, min_nbh=0,
                         drop_same_subhalo=False, keep_incomplete=False,
                         drop_seed_seed=False, validate=True,
                         with_bh_accretion=False, illustris_bh_schema=False,
                         progenitor_scheme='bh_track',
                         require_progenitor_hosts=False):

    base_path = os.path.join(base_path, '')
    sim_name = os.path.basename(os.path.normpath(base_path))

    if outname is None:
        outname = f"bh-mergers_brahma_{sim_name}_holodeck.hdf5"
    outpath = os.path.join(save_path, outname)

    print(f"\n=== BH merger file for {sim_name} ===")
    snapshot_numbers, snapshot_redshift, snapshot_scale_factor = snapshot_table(base_path)
    print(f"  {len(snapshot_numbers)} snapshots, "
          f"z = {snapshot_redshift[0]:.2f} -> {snapshot_redshift[-1]:.2f}")

    mergers = load_bh_mergers(base_path)
    n_mergers_raw = len(mergers['ScaleFactor'])

    host_snapshot, host_subhalo, chains = assign_subhalo_hosts(
        base_path, mergers, snapshot_numbers, snapshot_scale_factor,
        validate=validate, progenitor_scheme=progenitor_scheme)

    # ---- 6. flags and selection ------------------------------------------
    seed_mass, at_seed_mass, is_seed_seed, no_galaxy_merger = flag_seeding_artefacts(
        base_path, mergers, host_subhalo, host_snapshot,
        progenitor_scheme=progenitor_scheme)

    have_both_progenitors = ((host_subhalo[:, FIRST_PROGENITOR] >= 0) &
                             (host_subhalo[:, NEXT_PROGENITOR] >= 0))
    have_descendant = host_subhalo[:, DESCENDANT] >= 0

    print(f"\n  progenitor hosts resolved for both      : {have_both_progenitors.sum():6d}"
          f" / {n_mergers_raw}  ({have_both_progenitors.mean():.1%})")
    print(f"  descendant host resolved                : {have_descendant.sum():6d}"
          f" / {n_mergers_raw}  ({have_descendant.mean():.1%})")
    print(f"  no accompanying subhalo merger          : {no_galaxy_merger.sum():6d}  "
          f"(real BH mergers with no galaxy merger)")
    if progenitor_scheme == 'bh_track':
        seeded_in_gap = chains['progenitor_seeded_in_gap'].any(axis=1)
        print(f"  one or both BHs seeded in the gap       : {seeded_in_gap.sum():6d}  "
              f"({seeded_in_gap.mean():.1%}; no progenitor host exists for these, "
              f"see prog_origin)")
    print(f"  both BHs still at the seed mass         : {is_seed_seed.sum():6d}  "
          f"({is_seed_seed.mean():.1%}; M_seed = {seed_mass:g} code units, "
          f"spurious seed mergers, Kelley+2017)")

    # The descendant is the subhalo the BH merger actually happens in, so that
    # alone defines the sample; the tree progenitors are extra context and stay
    # at zero where the tree has none.
    keep = np.ones(n_mergers_raw, dtype=bool) if keep_incomplete else have_descendant.copy()
    if drop_same_subhalo:
        keep &= ~no_galaxy_merger
    if drop_seed_seed:
        keep &= ~is_seed_seed
        print(f"  after dropping seed-seed pairs          : {keep.sum():6d}")

    if min_ngas or min_ndm or min_nstar or min_nbh:
        print("  applying particle-number cut on the descendant host ...")
        lentype = gather_subhalo_properties(base_path, host_snapshot, host_subhalo,
                                            fields=['SubhaloLenType'],
                                            quiet=True)['SubhaloLenType']
        descendant_lentype = lentype[:, :, DESCENDANT]
        keep &= ((descendant_lentype[:, GAS] >= min_ngas) &
                 (descendant_lentype[:, DARK_MATTER] >= min_ndm) &
                 (descendant_lentype[:, STARS] >= min_nstar) &
                 (descendant_lentype[:, BLACK_HOLES] >= min_nbh))
        print(f"  particle-number cut keeps               : {keep.sum():6d}")

    if require_progenitor_hosts:
        # Pop_cosmosim builds sepa from the sum of the progenitor stellar
        # half-mass radii and mbulge from their stellar mass-in-radius, and
        # rejects the file outright if either is zero.  A subhalo can be
        # resolved and still carry no stellar mass, so test the two fields
        # themselves rather than a star-particle count.
        print("  requiring both progenitor hosts to carry stellar mass ...")
        stellar = gather_subhalo_properties(
            base_path, host_snapshot, host_subhalo,
            fields=['SubhaloHalfmassRadType', 'SubhaloMassInRadType'], quiet=True)
        progenitor_radius = stellar['SubhaloHalfmassRadType'][:, STARS, :2]
        progenitor_bulge = stellar['SubhaloMassInRadType'][:, STARS, :2]
        keep &= (have_both_progenitors &
                 (progenitor_radius > 0).all(axis=1) &
                 (progenitor_bulge > 0).all(axis=1))
        print(f"  progenitor-host requirement keeps       : {keep.sum():6d}")

    n_kept = int(keep.sum())
    print(f"\n  --> writing {n_kept} mergers\n")
    if n_kept == 0:
        print("  nothing to write; aborting.")
        return None

    mergers = {name: value[keep] for name, value in mergers.items()}
    chains = {name: value[keep] for name, value in chains.items()}
    host_snapshot = host_snapshot[keep]
    host_subhalo = host_subhalo[keep]
    at_seed_mass = at_seed_mass[keep]
    is_seed_seed = is_seed_seed[keep]
    no_galaxy_merger = no_galaxy_merger[keep]

    # ---- 7. host galaxy properties ---------------------------------------
    print("  gathering subhalo catalog properties:")
    properties = gather_subhalo_properties(base_path, host_snapshot, host_subhalo)

    header = load_header(base_path, int(snapshot_numbers[-1]))
    hubble = float(header['HubbleParam'])
    box_size_ckpc = float(header['BoxSize'])              # ckpc/h
    box_size_mpc = box_size_ckpc / 1000.0 / hubble

    # Scale factor of each component's own snapshot (for comoving -> physical).
    # Unresolved components get 0, not NaN, so that every quantity derived from
    # them stays at zero like the subhalo fields do (a tree progenitor can be
    # missing while the descendant is perfectly well resolved).
    scale_factor_of_snapshot = np.zeros(int(snapshot_numbers.max()) + 1)
    scale_factor_of_snapshot[snapshot_numbers] = snapshot_scale_factor
    component_scale_factor = scale_factor_of_snapshot[np.maximum(host_snapshot, 0)]
    component_scale_factor[host_snapshot < 0] = 0.0

    # BH ParticleID relevant to each component.  The remnant is the BH left
    # standing at the end of the chain, which is not always BH_ID1.
    bh_ids = np.stack([mergers['BH_ID1'], mergers['BH_ID2'], chains['remnant_bh']], axis=-1)

    bh_particle, bh_separation = None, None
    if with_bh_accretion:
        print("  reading per-BH PartType5 fields from the snapshots:")
        bh_particle = gather_bh_particle_properties(base_path, host_snapshot, bh_ids)
        n_missing = int(np.isnan(bh_particle['BH_Mdot'][:, :2]).any(axis=1).sum())
        print(f"    per-BH Mdot recovered for {n_kept - n_missing} / {n_kept} mergers "
              f"(both progenitors)")

        print("  computing BH-BH separations at the progenitor snapshot:")
        bh_separation = bh_pair_separation(base_path, host_snapshot, bh_ids,
                                           box_size_ckpc, component_scale_factor, hubble)
        n_recovered = int(np.isfinite(bh_separation).sum())
        print(f"    recovered for {n_recovered} / {n_kept}; "
              f"median {np.nanmedian(bh_separation) / KPC:.1f} kpc")

    # ---- units: code -> CGS ----------------------------------------------
    code_mass_to_g = 1.0e10 / hubble * MSUN

    # `time` is what holodeck reads as `scafa` from column 2; use the true merger
    # scale factor there rather than the descendant snapshot's.
    time = component_scale_factor.copy()
    time[:, DESCENDANT] = mergers['ScaleFactor']

    # holodeck uses SubhaloBHMass[:, :2] as the binary component masses, so give
    # it the actual merging BH masses rather than the host-subhalo totals.
    bh_mass1 = mergers['BH_Mass1'] * code_mass_to_g
    bh_mass2 = mergers['BH_Mass2'] * code_mass_to_g
    binary_bh_mass = np.stack([bh_mass1, bh_mass2, bh_mass1 + bh_mass2], axis=-1)
    host_bh_mass = properties['SubhaloBHMass'] * code_mass_to_g   # aggregate, for reference

    halfmass_radius = (properties['SubhaloHalfmassRadType']
                       * (component_scale_factor[:, None, :] / hubble) * KPC)   # [cm]
    mass_in_radius = properties['SubhaloMassInRadType'] * code_mass_to_g        # [g]
    mass_by_type = properties['SubhaloMassType'] * code_mass_to_g               # [g]
    velocity_dispersion = properties['SubhaloVelDisp'] * KMS                    # [cm/s]
    subhalo_mass = properties['SubhaloMass'] * code_mass_to_g                   # [g]

    first_progenitor_mass = subhalo_mass[:, FIRST_PROGENITOR]
    next_progenitor_mass = subhalo_mass[:, NEXT_PROGENITOR]
    with np.errstate(divide='ignore', invalid='ignore'):
        progenitor_mass_ratio = np.where(first_progenitor_mass > 0,
                                         next_progenitor_mass / first_progenitor_mass, 0.0)
        bh_mass_ratio = np.where(bh_mass1 > 0, bh_mass2 / bh_mass1, 0.0)

    # The BH merger catalog records NO separation at merger; the closest thing it
    # has is the smoothing length, the scale within which AREPO triggers the
    # (numerical) merger.  Hsml is recorded AT the merger, so convert with the
    # merger scale factor -- not snap_before's, which is what the subhalo radii use.
    smoothing_length = (np.stack([mergers['BH_Hsml1'], mergers['BH_Hsml2']], axis=-1)
                        * (mergers['ScaleFactor'][:, None] / hubble) * KPC)     # [cm]

    # Kelley+2017 convention: the binary "forms" at the separation within which
    # AREPO triggered the merger, taken as BH_Hsml of the MORE MASSIVE BH.
    # (Luke Kelley, TNG forum: an upper bound, good to about a factor 2.)
    more_massive = np.argmax(np.stack([mergers['BH_Mass1'], mergers['BH_Mass2']],
                                      axis=-1), axis=1)
    kelley_separation = smoothing_length[np.arange(n_kept), more_massive]

    n_zero_radius = int((halfmass_radius[:, STARS, :2].sum(axis=-1) == 0).sum())
    if n_zero_radius:
        print(f"  NOTE: {n_zero_radius} mergers have zero stellar half-mass radius in both "
              f"progenitors\n        -> Pop_cosmosim would give sepa=0; pass fixed_sepa=... "
              f"or cut on min_nstar.")

    # ---- write -----------------------------------------------------------
    with h5py.File(outpath, 'w') as output:
        output.attrs['created'] = str(datetime.datetime.now())
        output.attrs['source'] = ('BRAHMA BH merger catalog (blackhole_mergers) + '
                                  'bhdata_with_subhalos + SubLink tree')
        output.attrs['sim_name'] = sim_name
        output.attrs['basePath'] = base_path
        # both spellings are read downstream: holodeck's Pop_cosmosim wants
        # `HubbleParam`, convert_brahma_to_holodeck_format.py wants `hubbleParam`
        output.attrs['HubbleParam'] = hubble
        output.attrs['hubbleParam'] = hubble
        output.attrs['Omega0'] = float(header['Omega0'])
        output.attrs['OmegaLambda'] = float(header['OmegaLambda'])
        output.attrs['box_volume_mpc'] = box_size_mpc**3
        output.attrs['part_names'] = PART_NAMES
        output.attrs['part_types'] = PART_TYPES
        output.attrs['min_parts'] = np.array([min_ngas, min_ndm, min_nstar, min_nbh])
        output.attrs['snapshots'] = snapshot_numbers
        output.attrs['redshifts'] = snapshot_redshift
        output.attrs['num_mergers'] = n_kept
        output.attrs['num_mergers_raw'] = n_mergers_raw
        output.attrs['host_scheme'] = f'descendant=bh_chain, progenitors={progenitor_scheme}'
        output.attrs['progenitor_scheme'] = progenitor_scheme
        output.attrs['seed_mass_code'] = seed_mass
        output.attrs['seed_mass_msun'] = seed_mass * 1.0e10 / hubble
        output.attrs['dropped_seed_seed'] = bool(drop_seed_seed)
        output.attrs['dropped_same_subhalo'] = bool(drop_same_subhalo)
        output.attrs['required_progenitor_hosts'] = bool(require_progenitor_hosts)
        output.attrs['merger_components_in_data_arrays'] = (
            '(host_of_BH_ID1_at_snap_before, host_of_BH_ID2_at_snap_before, '
            'descendant_host)' if progenitor_scheme == 'bh_track' else
            '(tree_first_prog, tree_next_prog, descendant_host)')
        output.attrs['notes'] = ('SubhaloBHMass[:, :2] are the ACTUAL merging BH masses '
                                 'from the BH merger catalog, not the host-subhalo '
                                 'aggregate BH mass (that is stored separately as '
                                 'SubhaloBHMass_host). time[:, 2] is the ACTUAL BH '
                                 'merger scale factor.')

        def write(name, data, shape, units):
            output.create_dataset(name, data=data)
            output[name].attrs['dataShape'] = shape
            output[name].attrs['units'] = units

        # --- required by holodeck Pop_cosmosim ---
        write('time', time, '(Nmrg, 3)', 'scale factor []')
        write('SubhaloBHMass', binary_bh_mass, '(Nmrg, 3)', '[g]')
        write('SubhaloHalfmassRadType', halfmass_radius, '(Nmrg, 6, 3)', '[cm]')
        write('SubhaloMassInRadType', mass_in_radius, '(Nmrg, 6, 3)', '[g]')
        write('SubhaloMassType', mass_by_type, '(Nmrg, 6, 3)', '[g]')
        write('SubhaloVelDisp', velocity_dispersion, '(Nmrg, 3)', '[cm/s]')
        # --- optional, read by Pop_cosmosim in a try/except ---
        write('ProgMassRatio', progenitor_mass_ratio, 'Nmrg',
              'npMass / fpMass.  Under progenitor_scheme=bh_track the components '
              'follow (BH_ID1, BH_ID2), not galaxy mass, so this is NOT bounded '
              'by 1; use min(r, 1/r) for the mass ratio')
        write('fpMass', first_progenitor_mass, 'Nmrg', '[g]')
        write('npMass', next_progenitor_mass, 'Nmrg', '[g]')
        # --- BH-merger specific bookkeeping ---
        write('SubhaloBHMass_host', host_bh_mass, '(Nmrg, 3)', '[g]')
        write('SubhaloLenType', properties['SubhaloLenType'], '(Nmrg, 6, 3)', 'none')
        write('subhaloid_prog', host_subhalo[:, :2], '(Nmrg, 2)', 'Subfind index')
        write('snap_prog', host_snapshot[:, :2], '(Nmrg, 2)', 'none')
        write('subhaloid_remnant', host_subhalo[:, DESCENDANT], 'Nmrg', 'Subfind index')
        write('snap_remnant', host_snapshot[:, DESCENDANT], 'Nmrg', 'none')
        write('a_snap', component_scale_factor, '(Nmrg, 3)', 'scale factor []')
        write('scalefactor_merger', mergers['ScaleFactor'], 'Nmrg', 'scale factor []')
        write('redshift_merger', 1.0 / mergers['ScaleFactor'] - 1.0, 'Nmrg', 'none')
        write('BH_ID1', mergers['BH_ID1'], 'Nmrg', 'none')
        write('BH_ID2', mergers['BH_ID2'], 'Nmrg', 'none')
        write('BH_Mass1', bh_mass1, 'Nmrg', '[g]')
        write('BH_Mass2', bh_mass2, 'Nmrg', '[g]')
        write('BHMassRatio', bh_mass_ratio, 'Nmrg', 'none')
        write('same_subhalo', no_galaxy_merger.astype(np.uint8), 'Nmrg',
              '1 = both BHs already shared one subhalo at snap_before, i.e. no '
              'subhalo merger accompanied this BH merger.  0 where either BH is '
              'unresolved -- check prog_origin before reading 0 as "they merged"'
              if progenitor_scheme == 'bh_track' else
              '1 = no subhalo merger accompanied this BH merger (the descendant '
              'has no NextProgenitor in the SubLink tree)')
        # --- how each progenitor BH was resolved at snap_before ---
        write('prog_origin', chains['progenitor_origin'], '(Nmrg, 2)',
              'per BH (BH_ID1, BH_ID2): '
              + '; '.join(f'{code} = {name}' for code, name in sorted(ORIGIN_NAMES.items())))
        write('prog_seeded_in_gap', chains['progenitor_seeded_in_gap'].astype(np.uint8),
              '(Nmrg, 2)',
              '1 = this BH (BH_ID1, BH_ID2) did not exist at snap_before, so it has '
              'no progenitor host: either seeded between snap_before and the merger '
              '(prog_origin 3) or absent from that snapshot with no seeding record '
              '(prog_origin 4)')
        # --- seeding artefact flags (Kelley+2017 sec 2.1); see notebook section 8 ---
        write('seed_seed', is_seed_seed.astype(np.uint8), 'Nmrg',
              '1 = BOTH BHs still at the seeding mass, i.e. neither ever accreted. '
              'These have q = 1 by construction and are the spurious-seed-merger '
              'population; recommended to exclude.')
        write('at_seed_mass', at_seed_mass.astype(np.uint8), '(Nmrg, 2)',
              '1 = this component (BH1, BH2) is still at the seeding mass')
        # --- chain bookkeeping; chain_size > 1 = triple-interaction candidate ---
        write('chain_id', chains['chain_id'], 'Nmrg',
              'mergers sharing a chain_id happen between the same two snapshots '
              'and share a BH, so they share a descendant subhalo')
        write('chain_size', chains['chain_size'], 'Nmrg',
              'number of BH mergers in this chain (BHs involved = chain_size + 1)')
        write('chain_rank', chains['chain_rank'], 'Nmrg',
              'position of this merger within its chain, in time order')
        write('BH_ID_remnant', chains['remnant_bh'], 'Nmrg',
              'BH left standing at the end of the chain; hosts the descendant subhalo')
        # --- separations ---
        write('BH_Hsml', smoothing_length, '(Nmrg, 2)',
              '[cm] smoothing length of each BH at the merger; the sim triggers a '
              'merger when the BHs are within this scale -- NOT a GW coalescence radius')
        write('sepa_kelley', kelley_separation, 'Nmrg',
              '[cm] BH_Hsml of the more massive BH = Kelley+2017 binary formation separation')
        # --- accretion: host-subhalo aggregate, always available ---
        write('SubhaloBHMdot',
              properties['SubhaloBHMdot'] * MDOT_CODE_TO_MSUN_PER_YR * MSUN / YR,
              '(Nmrg, 3)', '[g/s]')
        # --- per-BH quantities, only when --with-bh-accretion was used ---
        if bh_particle is not None:
            for name in ['BH_Mdot', 'BH_MdotBondi', 'BH_MdotEddington']:
                write(name, bh_particle[name] * MDOT_CODE_TO_MSUN_PER_YR * MSUN / YR,
                      '(Nmrg, 3)', '[g/s]')
            write('BH_EddRatio', bh_particle['BH_Mdot'] / bh_particle['BH_MdotEddington'],
                  '(Nmrg, 3)', 'none')
            write('BH_Mass_snap', bh_particle['BH_Mass'] * code_mass_to_g, '(Nmrg, 3)', '[g]')
            write('BH_Density', bh_particle['BH_Density'], '(Nmrg, 3)', 'code units')
            write('BH_Progs',
                  np.nan_to_num(bh_particle['BH_Progs'], nan=-1).astype(np.int64),
                  '(Nmrg, 3)', 'number of BHs merged into this one')
            write('Time_Of_Seeding', bh_particle['Time_Of_Seeding'], '(Nmrg, 3)',
                  'scale factor at seeding []')
        if bh_separation is not None:
            write('sepa_bh_prog', bh_separation, 'Nmrg',
                  '[cm] actual BH-BH separation at the progenitor snapshot '
                  '(NaN where unavailable)')

    print(f"Saved {outpath}")

    if illustris_bh_schema:
        write_illustris_schema(outpath, mergers, properties, hubble, box_size_mpc)

    return outpath


def write_illustris_schema(outpath, mergers, properties, hubble, box_size_mpc):
    """Companion file in the layout Pop_Illustris(bh_merger_data_flag=True) reads.

    That code path expects code units and takes `sepa` from the DESCENDANT
    subhalo's stellar half-mass radius (not the sum over the two progenitors).
    """
    alt_path = outpath.replace('.hdf5', '_PopIllustris.hdf5')
    with h5py.File(alt_path, 'w') as companion:
        companion.create_dataset('metadata/hubble_param_100', data=hubble)
        companion.create_dataset('metadata/box_length_mpc', data=box_size_mpc)
        companion.create_dataset(
            'blackhole-mergers/bh_mass',
            data=np.stack([mergers['BH_Mass1'], mergers['BH_Mass2']], axis=-1))
        companion.create_dataset('blackhole-mergers/scafa', data=mergers['ScaleFactor'])
        companion.create_dataset(
            'subhalos/SubhaloLenType',
            data=properties['SubhaloLenType'][:, :, DESCENDANT])
        companion.create_dataset(
            'subhalos/SubhaloHalfmassRadType',
            data=properties['SubhaloHalfmassRadType'][:, :, DESCENDANT])
    print(f"Saved {alt_path}  (Pop_Illustris bh_merger_data_flag=True schema)")
    print("  NOTE: that code path converts radii with *1e3*PC/hubbleParam and applies")
    print("        NO scale factor, so its `sepa` is comoving, not physical.")


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('basePath',
                        help='BRAHMA run directory (contains blackhole_mergers.hdf5)')
    parser.add_argument('savePath', help='directory to write the output file into')
    parser.add_argument('--outname', default=None, help='output filename')
    parser.add_argument('--min-nstar', type=int, default=0)
    parser.add_argument('--min-ndm', type=int, default=0)
    parser.add_argument('--min-ngas', type=int, default=0)
    parser.add_argument('--min-nbh', type=int, default=0)
    parser.add_argument('--drop-same-subhalo', action='store_true',
                        help='drop BH mergers with no accompanying subhalo merger (the '
                             'descendant has no NextProgenitor).  Recommended: this is the '
                             'physical version of the Kelley+2017 mass cut.')
    parser.add_argument('--drop-seed-seed', action='store_true',
                        help='drop mergers where BOTH BHs are still at the seeding mass. '
                             'Recommended: they are spurious seed mergers (Kelley+2017 sec '
                             '2.1) and they put a delta function at q = 1 in the mass-ratio '
                             'distribution.  The seed_seed flag is written either way.')
    parser.add_argument('--keep-incomplete', action='store_true',
                        help='keep mergers with unresolved hosts (subhalo fields left at 0)')
    parser.add_argument('--require-progenitor-hosts', action='store_true',
                        help='keep only mergers whose two progenitor hosts both carry '
                             'stellar mass.  Required by holodeck: Pop_cosmosim takes the '
                             'initial separation from the sum of the progenitor stellar '
                             'half-mass radii and mbulge from their stellar mass-in-radius, '
                             'and refuses the file if either is zero.')
    parser.add_argument('--no-validate', action='store_true',
                        help='skip cross-checking the BH->subhalo map against SubhaloLenType')
    parser.add_argument('--illustris-bh-schema', action='store_true',
                        help='also write a companion file in the layout expected by '
                             'Pop_Illustris(bh_merger_data_flag=True)')
    parser.add_argument('--progenitor-scheme', choices=['bh_track', 'tree'],
                        default='bh_track',
                        help="where the two progenitor hosts come from.  'bh_track' "
                             "(default) tracks BH_ID1 and BH_ID2 back to the last "
                             "snapshot before the merger and takes the subhalos they "
                             "were actually in, flagging BHs that were seeded inside "
                             "the snapshot gap.  'tree' is the older scheme: the "
                             "descendant's FirstProgenitor / NextProgenitor in the "
                             "SubLink tree.")
    parser.add_argument('--with-bh-accretion', action='store_true',
                        help='also read per-BH BH_Mdot / BH_MdotEddington / Coordinates '
                             'from the snapshot PartType5 data (adds ~2 min)')
    args = parser.parse_args()

    build_bh_merger_file(args.basePath, args.savePath, outname=args.outname,
                         min_nstar=args.min_nstar, min_ndm=args.min_ndm,
                         min_ngas=args.min_ngas, min_nbh=args.min_nbh,
                         drop_same_subhalo=args.drop_same_subhalo,
                         keep_incomplete=args.keep_incomplete,
                         drop_seed_seed=args.drop_seed_seed,
                         validate=not args.no_validate,
                         with_bh_accretion=args.with_bh_accretion,
                         illustris_bh_schema=args.illustris_bh_schema,
                         progenitor_scheme=args.progenitor_scheme,
                         require_progenitor_hosts=args.require_progenitor_hosts)


if __name__ == '__main__':
    main()
