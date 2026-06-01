import os
import sys
import numpy as np
import h5py
import matplotlib.pyplot as plt
from cosmo_sim_tools import brahma as il_brahma
sys.path.append('/home/pranavsatheesh/arepo_package/')
import arepo_package as arepo
import illustris_python as il
from astro_constants import KPC, MSUN


def load_brahma_merger_file(fpath):
    """Load raw data from a BRAHMA merger HDF5 file."""
    header = {}
    data = {}
    with h5py.File(fpath, 'r') as hf:
        for attr_key, attr_val in hf.attrs.items():
            header[attr_key] = attr_val
        for key in hf.keys():
            data[key] = hf[key][()]
    return header, data


def convert_to_holodeck_format(header, data, basePath):
    """
    Convert BRAHMA merger data to the format expected by holodeck Pop_cosmosim.

    Last axis of subhalo arrays = (FirstProg, NextProg, Descendant).

    holodeck requires (all CGS):
        time                   : (N, 3) scale-factor [] for (FirstProg, NextProg, Descendant)
        SubhaloBHMass          : (N, 3) BH masses [g]
        SubhaloHalfmassRadType : (N, 6, 3) half-mass radii [cm]
        SubhaloMassInRadType   : (N, 6, 3) mass within half-mass radius [g]
        SubhaloMassType        : (N, 6, 3) total mass by type [g]
        SubhaloVelDisp         : (N, 3) velocity dispersion [cm/s]
    """
    skip_attrs = {'merger_components_in_data_arrays'}
    out_header = {k: v for k, v in header.items() if k not in skip_attrs}
    h = header['hubbleParam']
    out_header['HubbleParam'] = h

    # All three components: (FirstProg, NextProg, Descendant)
    all_snaps = data['snaps']         # (N, 3)
    all_shids = data['shids_subf']    # (N, 3)
    N = all_snaps.shape[0]

    # Map snap number -> scale factor for each component
    brahma_snapshots, brahma_redshifts = arepo.get_snapshot_redshift_correspondence(basePath)
    snap_to_scalefactor = {int(s): 1.0 / (1.0 + z)
                           for s, z in zip(brahma_snapshots, brahma_redshifts)}
    a_all = np.array([[snap_to_scalefactor[int(s)] for s in row] for row in all_snaps])  # (N, 3)
    time = a_all                      # (N, 3) for (FirstProg, NextProg, Descendant)

    # Load subhalo fields for each unique snap across all components
    fields = ['SubhaloBHMass', 'SubhaloHalfmassRadType',
              'SubhaloMassInRadType', 'SubhaloMassType', 'SubhaloVelDisp']

    unique_snaps = np.unique(all_snaps)
    subhalo_cache = {}
    for snap in unique_snaps:
        subhalo_cache[int(snap)] = il_brahma.groupcat.loadSubhalos_postprocessed(
            basePath, int(snap), fields=fields
        )

    SubhaloBHMass          = np.zeros((N, 3))
    SubhaloHalfmassRadType = np.zeros((N, 6, 3))
    SubhaloMassInRadType   = np.zeros((N, 6, 3))
    SubhaloMassType        = np.zeros((N, 6, 3))
    SubhaloVelDisp         = np.zeros((N, 3))

    for i in range(N):
        for c in range(3):  # 0=FirstProg, 1=NextProg, 2=Descendant
            snap = int(all_snaps[i, c])
            shid = int(all_shids[i, c])
            sub = subhalo_cache[snap]
            SubhaloBHMass[i, c]              = sub['SubhaloBHMass'][shid]
            SubhaloHalfmassRadType[i, :, c]  = sub['SubhaloHalfmassRadType'][shid]
            SubhaloMassInRadType[i, :, c]    = sub['SubhaloMassInRadType'][shid]
            SubhaloMassType[i, :, c]         = sub['SubhaloMassType'][shid]
            SubhaloVelDisp[i, c]             = sub['SubhaloVelDisp'][shid]

    # Unit conversions (BRAHMA/TNG specs: https://www.tng-project.org/data/docs/specifications/)
    SubhaloBHMass          = SubhaloBHMass * 1e10 / h * MSUN                          # (N, 3) [g]
    # per-component scale factor for radii: a_all (N, 3) broadcast over parttype axis
    SubhaloHalfmassRadType = SubhaloHalfmassRadType * (a_all[:, None, :] / h) * KPC   # ckpc/h -> [cm]
    SubhaloMassInRadType   = SubhaloMassInRadType * 1e10 / h * MSUN                   # [g]
    SubhaloMassType        = SubhaloMassType * 1e10 / h * MSUN                        # [g]
    SubhaloVelDisp         = SubhaloVelDisp * 1e5                                     # km/s -> (N, 3) [cm/s]

    out_data = {
        # Required by holodeck Pop_cosmosim
        'time':                   time,
        'SubhaloBHMass':          SubhaloBHMass,
        'SubhaloHalfmassRadType': SubhaloHalfmassRadType,
        'SubhaloMassInRadType':   SubhaloMassInRadType,
        'SubhaloMassType':        SubhaloMassType,
        'SubhaloVelDisp':         SubhaloVelDisp,
        # Optional — read by Pop_cosmosim in try/except block
        'ProgMassRatio':    data['ProgMassRatio'],
        'fpMass':           data['fpMass'] * 1e10 / h * MSUN,
        'npMass':           data['npMass'] * 1e10 / h * MSUN,
        # Bookkeeping
        'subhaloid_prog':   data['shids_subf'][:, :2],
        'snap_prog':        data['snaps'][:, :2],
    }

    return out_header, out_data

def save_holodeck_file(out_fpath, header, data):
    """Write converted data to an HDF5 file readable by holodeck."""
    with h5py.File(out_fpath, 'w') as hf:
        for key, val in header.items():
            hf.attrs[key] = val
        for key, val in data.items():
            hf.create_dataset(key, data=val)
    print(f"Saved holodeck-format file: {out_fpath}")



if __name__ == '__main__':

    basePath = sys.argv[1] #base path to simulation
    merger_file = sys.argv[2] #merger file path
    out_fpath = sys.argv[3] #output file path

    header, data = load_brahma_merger_file(merger_file)
   

    print("Converting to holodeck format...")
    out_header, out_data = convert_to_holodeck_format(header, data, basePath)

    save_holodeck_file(out_fpath, out_header, out_data)