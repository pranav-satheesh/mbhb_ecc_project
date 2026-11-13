#!/usr/bin/env python
"""
brahma_cEvolution_plots.py

Take one or more BRAHMA seed-model merger files (holodeck format) and generate
the eccentric-evolution comparison plots:

  1. All-merger rate vs redshift, BEFORE evolution, overlaying every seed model.
  2. Eccentricity vs binary mass in the PTA and LISA bands, for the four
     evolution models (f_edd = 0 [nCBD], 0.01, 0.10, 1.00) of each seed model.
  3. LISA sensitivity + characteristic strain of the n=2 and n=3 harmonics for
     the four evolution models of each seed model.
  4. Merger-rate distributions in M_b, q_b, e_b for the four evolution models
     of each seed model.

Usage
-----
python brahma_cEvolution_plots.py <brahma_basePath> <file1> [<file2> ...] \
       --outdir ../Figures
"""

import os
import argparse
import pickle

import numpy as np
import astropy.units as u
import matplotlib
# matplotlib.use('Agg')                 # headless backend for slurm
import matplotlib.pyplot as plt
import matplotlib.cm as cm

import holodeck as holo
from holodeck import utils, cosmo, plot
from holodeck.constants import MSOL, PC, YR
from holodeck.discrete import population
from holodeck.discrete import evolution as evo
from holodeck import accretion

import legwork as lw


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
ECCEN_INIT = 0.01      # initial eccentricity for all evolution models
NANOHZ     = 1e-9      # Hz
LISA_DUR_YR = 5.0      # LISA mission duration [yr]

# the four evolution models requested: (label, f_edd, use_CBD_torques)
# f_edd = 0 -> nCBD : GW + dynamical hardening only, no accretion, no CBD torques
# f_edd > 0 -> yCBD : add Siwek22 circumbinary-disk torques and accretion
MODEL_CONFIG = [
    ('nCBD',                 0.0,  False),
    (r'$f_{\rm Edd}=0.01$',  0.01, True),
    (r'$f_{\rm Edd}=0.1$',   0.1,  True),
    (r'$f_{\rm Edd}=1$',     1.0,  True),
]


# ---------------------------------------------------------------------------
# evolution builder
# ---------------------------------------------------------------------------
def build_evolutions(basePath, fname):
    """Build the eccentric evolutions for one seed-model file.

    All models start from e0 = ECCEN_INIT. f_edd = 0 uses GW + dynamical
    hardening only (no CBD torques, no accretion); f_edd > 0 adds the Siwek22
    circumbinary-disk torques and accretion.

    Returns
    -------
    pop  : the (un-evolved) population, used for the before-evolution rate
    runs : list of (evo, label, f_edd) tuples
    """
    pop = population.Pop_cosmosim(basepath=basePath, fname=fname)
    size = pop.size

    runs = []
    for label, f_edd, use_cbd in MODEL_CONFIG:
        eccen = np.ones(size) * ECCEN_INIT
        pop_mod = population.Pop_cosmosim(basepath=basePath, fname=fname, eccen=eccen)

        if use_cbd:
            hards = [
                holo.hardening.Hard_GW,
                holo.hardening.CBD_Torques(allow_softening=True),
                holo.hardening.Sesana_Scattering(),
                holo.hardening.Dynamical_Friction_NFW(attenuate=True),
            ]
            acc = accretion.Accretion(
                accmod='Siwek22', f_edd=f_edd, subpc=True, evol_mass=False, edd_lim=1.0,
            )
            evo_mod = evo.cEvolution(pop_mod, hards, acc=acc)
        else:
            # f_edd = 0 -> nCBD: drop CBD_Torques, no accretion object
            hards = [
                holo.hardening.Hard_GW,
                holo.hardening.Sesana_Scattering(),
                holo.hardening.Dynamical_Friction_NFW(attenuate=True),
            ]
            evo_mod = evo.cEvolution(pop_mod, hards)

        print(f"  evolving model '{label}' (f_edd={f_edd}) ...")
        evo_mod.evolve()
        runs.append((evo_mod, label, f_edd))

    return pop, runs


# ---------------------------------------------------------------------------
# rate / property helpers (from the notebook, made self-contained)
# ---------------------------------------------------------------------------
def merger_rate_from_pop(pop, RESAMPLE=None, verbose=True):
    """Per-binary differential merger rate at the *formation* (galaxy-merger)
    redshift pop.redz, BEFORE any dynamical evolution.

    Returns
    -------
    redz : redshift of each binary (pop.redz, filtered to z > 0)
    rate : per-binary rate [1/s]
    """
    Vc = pop._sample_volume_mpc3
    if RESAMPLE not in [None, 1.0]:
        Vc *= RESAMPLE

    redz = np.asarray(pop.redz)
    sel = redz > 0                       # drop any z<=0 (already at z=0)
    redz = redz[sel]
    if verbose:
        print(f"fraction with z>0: {utils.frac_str(sel)}")

    dzdt  = 1.0 / cosmo.dtdz(redz)                         # dz/dt [1/s]
    dVcdz = cosmo.dVcdz(redz, cgs=False).to('Mpc3').value  # dVc/dz [Mpc^3]
    rate  = dzdt * dVcdz / Vc / (1.0 + redz)               # [1/s] per binary

    if verbose:
        print(f"Total rate (before evolution): {rate.sum()*YR:.2e} [1/yr]")
    return redz, rate


def merger_rate_from_evo(evo_mod, pop, RESAMPLE=None, verbose=True):
    """Per-binary differential merger rate at the *coalescence* redshift, after
    evolution.

    Returns
    -------
    redz : redshift of each coalescing binary (evo_mod.redz at last_index)
    rate : per-binary rate [1/s]
    """
    Vc = pop._sample_volume_mpc3
    if RESAMPLE not in [None, 1.0]:
        Vc *= RESAMPLE

    coal = (evo_mod.redz[evo_mod._last_index] > 0)   # only coalescing binaries
    if verbose:
        print(f"fraction of coalescing binaries: {utils.frac_str(coal)}")

    coal_last_index = evo_mod._last_index[coal]
    coal_redz = evo_mod.redz[coal_last_index]

    dzdt  = 1.0 / cosmo.dtdz(coal_redz)
    dVcdz = cosmo.dVcdz(coal_redz, cgs=False).to('Mpc3').value
    rate  = dzdt * dVcdz / Vc / (1.0 + coal_redz)

    if verbose:
        print(f"Total rate (after evolution): {rate.sum()*YR:.2e} [1/yr]")
    return coal_redz, rate


def merger_properties_and_rate(evo_mod, pop, RESAMPLE=None, verbose=True):
    """Per-binary properties at coalescence and their differential merger rate.

    Returns total mass [Msol], mass ratio q=m2/m1<=1, redshift, eccentricity,
    and the per-binary rate [1/s].
    """
    Vc = pop._sample_volume_mpc3
    if RESAMPLE not in [None, 1.0]:
        Vc *= RESAMPLE

    coal = (evo_mod.redz[evo_mod._last_index] > 0)   # only coalescing binaries
    if verbose:
        print(f"fraction of coalescing binaries: {utils.frac_str(coal)}")

    coal_last_index = evo_mod._last_index[coal]

    # masses at coalescence -> total mass [Msol] and mass ratio
    m1 = evo_mod.mass[coal_last_index][:, 0].copy()
    m2 = evo_mod.mass[coal_last_index][:, 1].copy()
    bad = m1 < m2
    m1[bad], m2[bad] = m2[bad], m1[bad]      # ensure m1 >= m2
    mtot = (m1 + m2) / MSOL
    mrat = m2 / m1
    assert np.all(mrat <= 1.0)

    coal_redz = evo_mod.redz[coal_last_index]
    eccen = evo_mod.eccen[coal_last_index]

    dzdt  = 1.0 / cosmo.dtdz(coal_redz)
    dVcdz = cosmo.dVcdz(coal_redz, cgs=False).to('Mpc3').value
    rate  = dzdt * dVcdz / Vc / (1.0 + coal_redz)

    if verbose:
        print(f"Rate of detections is {rate.sum()*YR:.2e} [1/yr]")

    return mtot, mrat, coal_redz, eccen, rate


def eccen_vs_mass_at_fgw(evo_mod, ref_fgw, frame='obs', harmonic=2, n_bins=12,
                         mass_range=None, min_count=5, ax=None,
                         color='#1f77b4', label='band', band_alpha=0.2):
    """Median + 32nd/68th-percentile eccentricity vs total mass, evaluated at a
    fixed GW frequency `ref_fgw` [Hz] (observer frame by default)."""
    last_index = evo_mod._last_index
    first_index = getattr(evo_mod, "_first_index", None)
    if first_index is None:
        first_index = np.concatenate([[0], last_index[:-1] + 1])

    masses, eccs = [], []
    for fi, li in zip(first_index, last_index):
        sepa  = evo_mod.sepa[fi:li + 1]
        eccen = evo_mod.eccen[fi:li + 1]
        mtot  = evo_mod.mass[fi:li + 1].sum(axis=1)
        if sepa.size < 2:
            continue
        f_gw = harmonic * utils.kepler_freq_from_sepa(mtot, sepa)
        if frame == 'obs':
            f_gw = utils.fobs_from_frst(f_gw, evo_mod.redz[fi:li + 1])
        if not (f_gw.min() <= ref_fgw <= f_gw.max()):   # must reach this frequency
            continue
        order = np.argsort(f_gw)
        xf = np.log10(f_gw[order])
        eccs.append(np.interp(np.log10(ref_fgw), xf, eccen[order]))
        masses.append(np.interp(np.log10(ref_fgw), xf, mtot[order]))

    masses = np.array(masses) / MSOL
    eccs = np.array(eccs)
    if masses.size == 0:
        print(f"WARNING: no binaries reach f_gw = {ref_fgw:.2e} Hz ({label})")
        return ax, None, None, None, None

    m0 = masses.min() if mass_range is None else mass_range[0]
    m1 = masses.max() if mass_range is None else mass_range[1]
    edges = np.logspace(np.log10(m0), np.log10(m1), n_bins + 1)
    cent = np.sqrt(edges[:-1] * edges[1:])

    med = np.full(n_bins, np.nan); lo = med.copy(); hi = med.copy()
    for i in range(n_bins):
        sel = (masses >= edges[i]) & (masses < edges[i + 1])
        if np.count_nonzero(sel) >= min_count:
            med[i] = np.median(eccs[sel])
            lo[i]  = np.percentile(eccs[sel], 32)
            hi[i]  = np.percentile(eccs[sel], 68)
    good = np.isfinite(med)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(cent[good], lo[good], hi[good], color=color, alpha=band_alpha)
    ax.plot(cent[good], med[good], color=color, lw=2.5, marker='o', label=label)

    ax.set_xscale('log')
    ax.tick_params(which='both', direction='in', top=True, right=True)
    return ax, cent[good], med[good], lo[good], hi[good]


def find_gw_strain(evo_mod, n=2, verbose=False):
    """Characteristic strain of the n-th GW harmonic at ISCO for every
    coalescing binary."""
    coal = (evo_mod.redz[evo_mod._last_index] > 0)
    coal_last_index = evo_mod._last_index[coal]

    # final masses
    m1 = evo_mod.mass[coal_last_index][:, 0].copy()
    m2 = evo_mod.mass[coal_last_index][:, 1].copy()
    bad = m1 < m2
    m1[bad], m2[bad] = m2[bad], m1[bad]   # ensure m1 >= m2
    mrat = m2 / m1
    assert np.all(mrat <= 1.0)

    mc = utils.chirp_mass(m1, m2)
    mtot = m1 + m2

    coal_redz = evo_mod.redz[coal_last_index]
    ecc = evo_mod.eccen[coal_last_index]

    dcom = cosmo.z_to_dcom(coal_redz)

    # isco -> orbital frequency
    risco = utils.rad_isco(mtot)
    fisco_rst = utils.kepler_freq_from_sepa(mtot, risco)   # orbital freq, rest

    # n-th harmonic GW frequency:  f_n = n * f_orb
    fn_rst = n * fisco_rst
    fn_obs = fn_rst / (1.0 + coal_redz)

    # source strain (quadrupole/circular form, evaluated at orbital freq)
    hs = utils.gw_strain_source(mc, dcom, fisco_rst)

    # Peters-Mathews harmonic weighting g(n,e); g(2,0)=1 recovers circular result
    gne = utils.gw_freq_dist_func(n, ecc)
    hs_n = hs * np.sqrt(gne)

    dadt = utils.gw_hardening_rate_dadt(m1, m2, risco)
    dfdt, _ = utils.dfdt_from_dadt(dadt, risco, mtot=mtot, frst_orb=fisco_rst)

    ncycles = fn_rst**2 / dfdt
    hc = np.sqrt(ncycles) * hs_n

    if verbose:
        print("hs=", utils.stats(hs_n))
        print("hc=", utils.stats(hc))
        print("ncycles=", utils.stats(ncycles))

    return hs_n, hc, ncycles, fn_obs, mc


def _val(x):
    """astropy Quantity -> bare ndarray (Hz / dimensionless), else passthrough."""
    return np.asarray(x.value if hasattr(x, "value") else x)


def is_lisa_detectable(ff, hh, fobs, lisa_hc, verbose=True):
    ff, hh   = _val(ff), _val(hh)
    fo, lhc  = _val(fobs), _val(lisa_hc)
    order = np.argsort(fo)
    # interpolate the sensitivity curve in log-log, evaluate at each source freq
    sens = 10**np.interp(np.log10(ff), np.log10(fo[order]), np.log10(lhc[order]),
                         left=np.inf, right=np.inf)   # outside band -> not detectable
    sel = hh > sens
    if verbose:
        print(f"Fraction of detectable grid points:{utils.frac_str(sel)}")
    return sel


# ---------------------------------------------------------------------------
# plot 1 : merger rates before evolution (all seeds overlaid)
# ---------------------------------------------------------------------------
def plot_merger_rates_before_evolution(pops, names, outdir):
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = cm.get_cmap('tab10')(np.linspace(0, 1, 10))

    for i, (pop, name) in enumerate(zip(pops, names)):
        redz, rate = merger_rate_from_pop(pop)
        rate_yr = rate * YR                                  # -> [1/yr]

        bins = np.linspace(0, redz.max(), 10)
        hist, edges = np.histogram(redz, bins=bins, weights=rate_yr)
        dz = np.diff(edges)
        centers = 0.5 * (edges[:-1] + edges[1:])
        dndzdt = hist / dz                                   # [yr^-1]
        ax.step(centers, dndzdt, where='mid', lw=2.5, color=colors[i % 10],
                label=f'{name}')

    ax.set_yscale('log')
    ax.set_xlabel('Redshift', fontsize=16)
    ax.set_ylabel(r'$dn/dz\,dt^{\rm obs}\,[\rm yr^{-1}]$', fontsize=16)
    ax.set_title('All mergers (before evolution)', fontsize=16)
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.legend(fontsize=11)
    fig.tight_layout()
    out = os.path.join(outdir, 'all_merger_rates_before_evolution.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# plot 2 : eccentricity vs mass in PTA / LISA bands (per seed, all models)
# ---------------------------------------------------------------------------


def plot_eccen_vs_mass_bands(ax,runs, name, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # nCBD green, then viridis for the yCBD f_edd runs
    colors = ['green'] + list(cm.get_cmap('viridis')(
        np.linspace(0.15, 0.85, len(runs) - 1)))

    for (evo_mod, label, fedd), c in zip(runs, colors):
        eccen_vs_mass_at_fgw(evo_mod, ref_fgw=1e-8, ax=axes[0],
                             color=c, label=label)
        eccen_vs_mass_at_fgw(evo_mod, ref_fgw=1e-4, ax=axes[1],
                             color=c, label=label, min_count=3)

    axes[0].set_yscale('log', base=10)
    axes[0].set_title('PTA band (10 nHz)', fontsize=20)
    axes[0].legend()
    axes[0].set_xlabel(r'$M_{\rm b}\,[M_\odot]$', fontweight='bold')
    axes[0].set_ylabel(r'$e_{\rm b}$', fontweight='bold')

    axes[1].set_yscale('log', base=10)
    axes[1].set_title('LISA band (0.1 mHz)', fontsize=20)
    axes[1].set_xlabel(r'$M_{\rm b}\,[M_\odot]$', fontweight='bold')
    axes[1].set_ylabel(r'$e_{\rm b}$', fontweight='bold')

    fig.tight_layout()
    out = os.path.join(outdir, f'eb_vs_Mb_PTA_LISA_{name}.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# plot 3 : LISA sensitivity + characteristic strain (per seed, all models)
# ---------------------------------------------------------------------------
def plot_lisa_strain(runs, name, outdir):
    fobs = np.logspace(-7, 0, 1000) * u.Hz
    lisa_psd = lw.psd.power_spectral_density(f=fobs, t_obs=LISA_DUR_YR * u.yr)
    lisa_hc = np.sqrt(fobs * lisa_psd)
    lab = f"LISA ({LISA_DUR_YR:.1f} yr)"

    # shared chirp-mass colour scale across all panels
    all_mc = []
    for evo_mod, _, _ in runs:
        _, _, _, _, mc = find_gw_strain(evo_mod, n=2)
        all_mc.append(mc.flatten() / MSOL)
    smap = plot.smap(np.concatenate(all_mc), log=True)

    fig, axes = plt.subplots(1, len(runs), figsize=(7 * len(runs), 6),
                             sharey=True, squeeze=False)
    axes = axes[0]

    for ax, (evo_mod, label, fedd) in zip(axes, runs):
        ax.loglog(fobs, lisa_hc, label=lab)
        for n, marker in [(2, 'o'), (3, '^')]:
            hs, hc, ncycles, fn_obs, mc = find_gw_strain(evo_mod, n=n)
            ff, hh = fn_obs.flatten(), hc.flatten()
            colors = smap.to_rgba(mc.flatten() / MSOL)
            sel = is_lisa_detectable(ff, hh, fobs, lisa_hc)
            ax.scatter(ff[sel], hh[sel], alpha=0.6, s=20,
                       facecolors=colors[sel], marker=marker, label=f'$n={n}$')
        ax.set_xlabel("Frequency [Hz]")
        ax.set_title(label, fontsize=16)
        ax.legend(markerscale=1.0, fontsize=14)

    axes[0].set_ylabel("Characteristic Strain")
    fig.colorbar(smap, ax=list(axes), label=r'Chirp Mass $[M_\odot]$')

    out = os.path.join(outdir, f'LISA_strain_{name}.pdf')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {out}")


# ---------------------------------------------------------------------------
# plot 4 : rate distributions in M_b, q_b, e_b (per seed, all models)
# ---------------------------------------------------------------------------
def plot_rate_distributions(runs, pop, name, outdir, nbins=20):
    panels_labels = [r'$M_{\rm b}/M_\odot$', r'$q_{\rm b}$', r'$e_{\rm b}$']
    ranges = [(1e6, 1e9), (1e-1, 1e0), (1e-6, 1e-3)]

    # nCBD orange, yCBD runs in greens
    plot_colors = ['#d2691e'] + list(cm.get_cmap('Greens')(
        np.linspace(0.4, 0.9, len(runs) - 1)))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for (evo_mod, label, fedd), color in zip(runs, plot_colors):
        mtot, mrat, redz, eccen, rate = merger_properties_and_rate(
            evo_mod, pop, verbose=False)
        rate_yr = rate * YR
        quantities = [mtot, mrat, eccen]

        for ax, x, (xlo, xhi) in zip(axes, quantities, ranges):
            bins = np.logspace(np.log10(xlo), np.log10(xhi), nbins)
            hist, edges = np.histogram(x, bins=bins, weights=rate_yr)
            dlog = np.diff(np.log10(edges))           # -> dR/dlog10[bin]
            y = hist / dlog
            ax.stairs(y, edges, color=color, lw=2, label=label)

    for ax, xlabel in zip(axes, panels_labels):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(xlabel)
        ax.set_ylim(1e-2,)

    axes[0].legend(frameon=True, fontsize=15)
    axes[0].set_ylabel(r'$\dfrac{d\mathcal{R}}{d\log_{10}[\rm bin]}\,[\rm yr^{-1}]$',
                       fontsize=20)
    fig.tight_layout()
    out = os.path.join(outdir, f'merger_rates_M_q_e_{name}.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")

def set_plot_style(
    linewidth=2.5,
    spinewidth=1.5,
    titlesize=18,
    labelsize=20,
    ticksize=16,
    legendsize=16,
    bold=False,
):

    plt.rcParams.update({

        # Fonts
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": ticksize,

        # Axes
        "axes.linewidth": spinewidth,
        "axes.labelsize": labelsize,
        "axes.titlesize": titlesize,

        # Ticks
        "xtick.labelsize": ticksize,
        "ytick.labelsize": ticksize,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "xtick.minor.size": 3,
        "ytick.minor.size": 3,

        # Lines
        "lines.linewidth": linewidth,

        # Legend
        "legend.fontsize": legendsize,
        "legend.frameon": False,

        # Figure
        "figure.titlesize": titlesize,

        # Savefig
        "savefig.bbox": "tight",

        # Grid
        "grid.alpha": 0.15,
        "grid.linewidth": 0.5,
    })

    if bold:
        plt.rcParams.update({
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        })
# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate eccentric-evolution comparison plots for one or "
                    "more BRAHMA seed-model merger files.")
    parser.add_argument('basePath', help='brahma_basePath (directory)')
    parser.add_argument('fnames', nargs='+',
                        help='one or more brahma_file_name (seed models)')
    parser.add_argument('--outdir', default='../Figures',
                        help='directory to write figures into')
    parser.add_argument('--datadir', default='../Data',
                        help='directory to write evolution pickle files into')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.datadir, exist_ok=True)

    pops, names = [], []
    for fname in args.fnames:
        name = os.path.splitext(os.path.basename(fname))[0]
        print(f"\n=== Seed model: {name} ===")

        pop, runs = build_evolutions(args.basePath, fname)
        pops.append(pop)
        names.append(name)

        # save the un-evolved population + evolved models so the notebook can
        # load them and make the plots later
        pkl_path = os.path.join(args.datadir, f'evolution_{name}.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump({'pop': pop, 'runs': runs}, f)
        print(f"  saved -> {pkl_path}")

        # per-seed plots (2, 3, 4) -- disabled; plotting done in the notebook
        # plot_eccen_vs_mass_bands(runs, name, args.outdir)
        # plot_lisa_strain(runs, name, args.outdir)
        # plot_rate_distributions(runs, pop, name, args.outdir)

    # plot 1 : overlay all seeds (before evolution) -- disabled; done in notebook
    # print("\n=== before-evolution merger rates (all seeds) ===")
    # plot_merger_rates_before_evolution(pops, names, args.outdir)

    print("\nDone.")


if __name__ == '__main__':
    main()
