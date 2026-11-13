#!/usr/bin/env python
"""
bh_merger_gwb.py
================

Pieces needed to evolve a BRAHMA BH-merger population with the circumbinary-disk
model and to get a gravitational-wave background out of it.  Both exist because
the discrete holodeck pipeline was built around SubLink galaxy-merger files, and
BH-merger catalogs break two of its assumptions.

`SMHM_ClipRedz`
    `Dynamical_Friction_NFW` evaluates the Behroozi+2013 stellar-mass--halo-mass
    relation, whose interpolation grid stops at z = 10.  Galaxy-merger files never
    exceeded that; BH-merger catalogs reach z ~ 20, where the interpolation raises
    (and the error-reporting path then crashes in `utils.stats` on a scalar, hiding
    the real cause).  This subclass freezes the relation at its z = 10 edge instead
    of dropping the high-redshift binaries.

    This also needs to live in a module rather than a notebook: an evolution that
    is pickled with a `__main__`-defined SMHM class can only be unpickled somewhere
    that happens to define the same name.  Importing it from here keeps the caches
    loadable from any notebook or script.

`gwb_from_cevolution`
    `holodeck.gravwaves.GW_Discrete` cannot be used on a `cEvolution`: it calls
    `evo.at('fobs', ..., params=...)`, and `cEvolution.at` implements only
    `at('fobs', targets)`.  This reproduces holodeck's own
    `_gws_harmonics_at_evo_fobs` kernel against that interface.
"""

import numpy as np

from holodeck import cosmo, gravwaves, host_relations, utils


class SMHM_ClipRedz(host_relations.Behroozi_2013):
    """Behroozi+2013 SMHM evaluated at the top of its redshift grid when z exceeds it."""

    def halo_mass(self, mstar, redz, clip=True):
        redz = np.clip(redz, 0.0, np.max(self._redz_grid))
        return super().halo_mass(mstar, redz, clip=clip)


def gwb_from_cevolution(evo_mod, fobs_gw, nharms=30, nreals=20):
    """Characteristic strain of an eccentric `cEvolution` population.

    Parameters
    ----------
    evo_mod : holodeck.discrete.evolution.cEvolution
        Evolved population.
    fobs_gw : (F,) array
        Observer-frame GW frequency bin centres [1/s].
    nharms : int
        Number of orbital-frequency harmonics to sum.  Eccentric binaries radiate
        across many; a circular binary only needs n = 2.
    nreals : int
        Poisson realizations of the discrete population.

    Returns
    -------
    both, fore, back : (F, nreals) arrays
        Total, loudest-single-source, and background characteristic strain.

    Notes
    -----
    `cEvolution.at('fobs', ...)` takes observer-frame *orbital* frequency, so harmonic
    n of a GW frequency f sits at f/n, and the targets must increase monotonically.

    CBD torques may widen a binary, so `dadt` (and hence df/dt) can change sign.  The
    residence time per log-frequency goes as 1/|df/dt| either way, so the magnitude is
    used; holodeck's own kernel never meets this case because its hardening models are
    monotonic.
    """
    box_vol = evo_mod._sample_volume
    harm_range = np.arange(1, nharms + 1)
    nfreqs = len(fobs_gw)
    both = np.zeros((nfreqs, nreals))
    fore = np.zeros((nfreqs, nreals))

    for ii, fgw in enumerate(fobs_gw):
        lo = fobs_gw[0] if (ii == 0) else fobs_gw[ii - 1]
        hi = fobs_gw[1] if (ii == 0) else fobs_gw[ii]
        dlnf = np.log(hi) - np.log(lo)

        order = np.argsort(fgw / harm_range)
        targets = (fgw / harm_range)[order]
        harm_sorted = harm_range[order]

        data = evo_mod.at('fobs', targets)
        redz = data['redz']
        valid = np.isfinite(redz) & (redz > 0.0)
        if not np.any(valid):
            continue

        harms = harm_sorted[data['interp_idx']][valid]
        redz = redz[valid]
        mass = data['mass'][valid]
        sepa = data['sepa'][valid]
        eccen = data['eccen'][valid]
        dadt = data['dadt'][valid]
        fobs_orb = targets[data['interp_idx']][valid]

        frst_orb = utils.frst_from_fobs(fobs_orb, redz)
        dcom = cosmo.z_to_dcom(redz)
        mchirp = utils.chirp_mass(*mass.T)

        gne = utils.gw_freq_dist_func(harms, ee=eccen)
        near_circular = eccen < 1e-12
        gne[near_circular] = 0.0
        gne[near_circular & (harms == 2)] = 1.0

        hs2 = utils.gw_strain_source(mchirp, dcom, frst_orb) ** 2

        dfdt, _ = utils.dfdt_from_dadt(dadt, sepa, frst_orb=frst_orb)
        dfdt = np.abs(dfdt)

        num_binaries = utils.lambda_factor_dlnf(frst_orb, dfdt, redz, dcom=dcom) / box_vol * dlnf
        good = np.isfinite(num_binaries) & (num_binaries >= 0)
        if not np.any(good):
            continue

        temp = (hs2 * gne * (2.0 / harms) ** 2)[good]
        num_pois = gravwaves.poisson_as_needed(
            num_binaries[good][:, np.newaxis] * np.ones((int(good.sum()), nreals)))

        both[ii] = np.sum(temp[:, np.newaxis] * num_pois / dlnf, axis=0)
        present = temp[:, np.newaxis] * (num_pois > 0)
        fore[ii] = present.max(axis=0) if present.size else 0.0

    back = np.maximum(both - fore, 0.0)
    return np.sqrt(both), np.sqrt(fore), np.sqrt(back)


def gwb_holodeck_circular(evo_mod, fobs_gw_cents, fobs_gw_edges, nreals=20):
    """GWB background strain via holodeck's own `gravwaves.gws_from_sampled_strains`.

    Unlike `GW_Discrete`, that routine takes sampled strains plus integer weights rather than
    calling `Evolution.at(..., params=...)`, so it does work on a `cEvolution`.  It assumes
    circular binaries (f_gw = 2 f_orb, no harmonic spreading), which makes it a useful independent
    check on `gwb_from_cevolution` rather than a replacement for it: the two use the same
    normalization, since holodeck's `hc^2 = sum w hs^2 f/df` and the harmonic kernel's
    `hc^2 = sum hs^2 N/dlnf` agree given `dlnf = df/f`.

    On SM5_TNG the harmonic sum runs ~7% high at f = 1/yr and ~45% high in the lowest bin, which is
    the eccentric power at harmonics other than n = 2 that this circular version cannot see.

    Returns
    -------
    back : (F, nreals) array
        Background characteristic strain.
    """
    box_vol = evo_mod._sample_volume
    fo_all, hs_all, num_all = [], [], []

    for ii, fgw in enumerate(fobs_gw_cents):
        lo = fobs_gw_cents[0] if (ii == 0) else fobs_gw_cents[ii - 1]
        hi = fobs_gw_cents[1] if (ii == 0) else fobs_gw_cents[ii]
        dlnf = np.log(hi) - np.log(lo)

        data = evo_mod.at('fobs', np.array([fgw / 2.0]))   # orbital frequency for n = 2
        redz = data['redz']
        valid = np.isfinite(redz) & (redz > 0.0)
        if not np.any(valid):
            continue
        redz = redz[valid]
        mass = data['mass'][valid]

        frst_orb = utils.frst_from_fobs(np.full(redz.shape, fgw / 2.0), redz)
        dcom = cosmo.z_to_dcom(redz)
        hs = utils.gw_strain_source(utils.chirp_mass(*mass.T), dcom, frst_orb)

        dfdt, _ = utils.dfdt_from_dadt(data['dadt'][valid], data['sepa'][valid],
                                       frst_orb=frst_orb)
        num = utils.lambda_factor_dlnf(frst_orb, np.abs(dfdt), redz, dcom=dcom) / box_vol * dlnf
        good = np.isfinite(num) & (num >= 0)

        fo_all.append(np.full(int(good.sum()), fgw))
        hs_all.append(hs[good])
        num_all.append(num[good])

    fo = np.concatenate(fo_all)
    hs = np.concatenate(hs_all)
    num = np.concatenate(num_all)

    back = np.zeros((len(fobs_gw_cents), nreals))
    for rr in range(nreals):
        # gws_from_sampled_strains is only well defined for integral weights
        weights = gravwaves.poisson_as_needed(num)
        _, _, gwback = gravwaves.gws_from_sampled_strains(fobs_gw_edges, fo, hs, weights)
        back[:, rr] = gwback
    return back
