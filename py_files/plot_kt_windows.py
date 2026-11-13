#!/usr/bin/env python
"""
plot_kt_windows.py
==================

Figures for the per-merger environmental history K(t) = rho / c_s^3 produced by
`kt_windows_from_tracks.py`.

    fig 1  K(t) tracks, one panel per run: a random sample of individual
           histories behind the population median and 10-90 percentile band.
    fig 2  how long each window lasts, strict versus swallow-bounded, as CDFs.
    fig 3  window length against merger redshift, one panel per run.

Only the window length differs between the two definitions; the samples
themselves are shared, so fig 2 is the cost of the window choice in one picture.

Usage
-----
    python plot_kt_windows.py [--runs A B ...] [--data-dir Data] [--fig-dir Figures]
"""

import argparse
import os
import sys

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', 'holodeck'))
import matplotlib.pyplot as plt

REPOSITIONING_RUNS = ['SM5_TNG', 'SM5_LW10_TNG', 'SM5_LW10_LOWSPIN_TNG',
                      'SM5_LW10_LOWSPIN_RICH_TNG',
                      'SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5']

# validated categorical slots 1-5 (light mode); line charts use the adjacent pairlist
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
INK, INK_SOFT, GRID = '#0b0b0b', '#52514e', '#d9d8d3'

SHORT = {'SM5_TNG': 'SM5',
         'SM5_LW10_TNG': 'LW10',
         'SM5_LW10_LOWSPIN_TNG': 'LW10 lowspin',
         'SM5_LW10_LOWSPIN_RICH_TNG': 'LW10 lowspin rich',
         'SM5_FOF3000_STOCHASTIC_DGB_1e3_ESD_1e5': 'FOF3000 stochastic'}

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9.5,
    'axes.edgecolor': INK_SOFT, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_SOFT, 'ytick.color': INK_SOFT,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 8,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
})


def load_run(run_name, data_dir):
    """Return per-merger window metadata and a reader for each merger's K(t)."""
    win_path = os.path.join(data_dir, f'kt-windows_brahma_{run_name}.hdf5')
    trk_path = os.path.join(data_dir, f'bh-accretion-tracks_brahma_{run_name}.hdf5')
    with h5py.File(win_path, 'r') as w:
        meta = {k: w[k][:] for k in ['kt_offset', 'kt_length', 'duration_yr',
                                     'swallow_duration_yr', 'a_merge',
                                     'n_later_mergers', 'cut_reason']}
        meta['B_per_K'] = float(w.attrs['B_per_K'])
    with h5py.File(trk_path, 'r') as t:
        rho = t['rho'][:]
        cs = t['cs'][:]
        time_yr = t['time_yr'][:]
        merger_time_yr = t['merger_time_yr'][:]
    with np.errstate(divide='ignore', invalid='ignore'):
        meta['K'] = rho.astype(np.float64) / cs.astype(np.float64)**3
    meta['time_yr'] = time_yr
    meta['merger_time_yr'] = merger_time_yr
    return meta


def track_of(meta, i):
    """(time since merger [yr], K) for merger i."""
    start, n = meta['kt_offset'][i], meta['kt_length'][i]
    sl = slice(start, start + n)
    return meta['time_yr'][sl] - meta['merger_time_yr'][i], meta['K'][sl]


def percentile_band(meta, usable, grid_yr):
    """Median and 10-90 band of K across mergers, on a common time grid.

    Each merger contributes only where its own window reaches, so the band
    thins out at late times rather than being propped up by extrapolation.
    """
    lo = np.full(grid_yr.size, np.nan)
    mid = np.full(grid_yr.size, np.nan)
    hi = np.full(grid_yr.size, np.nan)
    count = np.zeros(grid_yr.size, dtype=int)
    columns = [[] for _ in grid_yr]
    for i in np.flatnonzero(usable):
        t, k = track_of(meta, i)
        if t.size < 2:
            continue
        inside = (grid_yr >= t[0]) & (grid_yr <= t[-1])
        if not inside.any():
            continue
        vals = np.interp(grid_yr[inside], t, k)
        for j, v in zip(np.flatnonzero(inside), vals):
            columns[j].append(v)
    for j, col in enumerate(columns):
        count[j] = len(col)
        if len(col) >= 20:
            lo[j], mid[j], hi[j] = np.percentile(col, [10, 50, 90])
    return lo, mid, hi, count


def figure_tracks(runs, data, fig_dir, seed=7):
    """Two views of K(t): one merger in full, and the population envelope.

    A single window drawn on a linear time axis (top) shows what the model
    actually integrates over -- order-of-magnitude swings on a few-Myr timescale.
    Overlaying many of those turns into noise, so the population goes underneath
    (bottom) as a median and 10-90 band on log time instead.
    """
    rng = np.random.default_rng(seed)
    ncol = len(runs)
    fig, axes = plt.subplots(2, ncol, figsize=(2.65 * ncol, 4.8))
    axes = np.atleast_2d(axes)
    grid = np.logspace(-1, 4.2, 150) * 1e6

    pooled = np.concatenate([data[r]['K'][np.isfinite(data[r]['K'])
                                          & (data[r]['K'] > 0)][::997]
                             for r in runs])
    ylim = (10 ** np.floor(np.log10(np.percentile(pooled, 2))),
            10 ** np.ceil(np.log10(np.percentile(pooled, 99.5))))

    for col, (run, color) in enumerate(zip(runs, SERIES)):
        meta = data[run]
        usable = meta['kt_length'] >= 10

        # --- top: one example, chosen for a window long enough to read
        ax = axes[0, col]
        duration = meta['duration_yr']
        choices = np.flatnonzero(usable & (duration > 150e6) & (duration < 700e6)
                                 & (meta['kt_length'] > 400))
        if choices.size == 0:
            choices = np.flatnonzero(usable)
        pick = int(rng.choice(choices))
        t, k = track_of(meta, pick)
        ax.plot(t / 1e6, k, lw=0.5, color=color, solid_capstyle='round')
        ax.set_yscale('log')
        ax.set_ylim(*ylim)
        ax.set_xlim(0, t[-1] / 1e6)
        ax.set_title(SHORT[run], color=INK)
        ax.set_xlabel('time since merger [Myr]')
        ax.grid(True, color=GRID, lw=0.5, alpha=0.8)
        ax.set_axisbelow(True)
        ax.text(0.03, 0.06, f'one merger\n{t[-1]/1e6:.0f} Myr, {k.size:,} samples',
                transform=ax.transAxes, fontsize=7, color=INK_SOFT, va='bottom',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=1.5))

        # --- bottom: the whole population
        ax = axes[1, col]
        lo, mid, hi, count = percentile_band(meta, usable, grid)
        good = np.isfinite(mid)
        ax.fill_between(grid[good] / 1e6, lo[good], hi[good],
                        color=color, alpha=0.30, lw=0)
        ax.plot(grid[good] / 1e6, mid[good], lw=2.0, color=INK,
                solid_capstyle='round')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(0.1, 2e4)
        ax.set_ylim(*ylim)
        ax.set_xlabel('time since merger [Myr]')
        ax.grid(True, which='major', color=GRID, lw=0.5, alpha=0.8)
        ax.set_axisbelow(True)
        ax.text(0.03, 0.06, f'all {int(usable.sum()):,} mergers',
                transform=ax.transAxes, fontsize=7, color=INK_SOFT, va='bottom',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.78, pad=1.5))
        if col:
            axes[0, col].set_yticklabels([])
            ax.set_yticklabels([])

    axes[0, 0].set_ylabel(r'$K(t)=\rho/c_s^3$  [code units]')
    axes[1, 0].set_ylabel(r'$K(t)$  [code units]')
    fig.suptitle('Environmental history of each numerical merger, '
                 'to the next merger in its chain',
                 fontsize=10.5, y=1.00, color=INK)
    fig.text(0.5, -0.04, 'top: a single window on a linear time axis    '
             'bottom: population median (black) and 10-90% band, log time    '
             r'($B = 1.737\times10^{-50}\,K$ in cgs)',
             ha='center', fontsize=7.5, color=INK_SOFT)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'kt_tracks_by_run.{ext}'),
                    bbox_inches='tight', dpi=170)
    plt.close(fig)


def figure_durations(runs, data, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for key, ax, title in [
            ('duration_yr', axes[0], 'strict: ends at the next merger in the chain'),
            ('swallow_duration_yr', axes[1], 'swallow: continues through mergers it survives')]:
        for run, color in zip(runs, SERIES):
            meta = data[run]
            d = meta[key][meta['kt_length'] > 0] / 1e6
            d = np.sort(d[d > 0])
            frac = np.arange(1, d.size + 1) / d.size
            ax.plot(d, frac, lw=2.0, color=color, label=SHORT[run],
                    solid_capstyle='round')
        ax.set_xscale('log')
        ax.set_xlim(1, 2e4)
        ax.set_title(title, color=INK)
        ax.set_xlabel('window length [Myr]')
        ax.grid(True, color=GRID, lw=0.5, alpha=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('fraction of mergers below')
    axes[0].legend(loc='upper left')
    # the delay a binary must survive before it reaches 1 pc, for scale
    for ax in axes:
        ax.axvline(70, color=INK_SOFT, lw=1.0, ls=(0, (4, 3)))
        ax.annotate('median delay to 1 pc', xy=(70, 0.96), xycoords=('data', 'axes fraction'),
                    xytext=(6, 0), textcoords='offset points',
                    fontsize=7.5, color=INK_SOFT, va='center', ha='left',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5))
    fig.suptitle('How much environmental history each merger gets',
                 fontsize=10.5, y=1.03, color=INK)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'kt_window_durations.{ext}'),
                    bbox_inches='tight', dpi=170)
    plt.close(fig)


def time_to_z0_myr(redshift):
    """Cosmic time from `redshift` to z = 0 [Myr] -- the longest window possible."""
    from holodeck import cosmo
    return np.asarray(cosmo.z_to_tlbk(redshift)) / (1e6 * 3.15576e7)


def figure_duration_vs_redshift(runs, data, fig_dir):
    ncol = len(runs)
    fig, axes = plt.subplots(1, ncol, figsize=(2.6 * ncol, 2.9), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, run, color in zip(axes, runs, SERIES):
        meta = data[run]
        ok = meta['kt_length'] > 0
        z = 1.0 / meta['a_merge'][ok] - 1.0
        d = meta['duration_yr'][ok] / 1e6
        keep = d > 0
        ax.plot(z[keep], d[keep], '.', ms=2.5, color=color, alpha=0.35,
                markeredgewidth=0)
        edges = np.linspace(0, 14, 15)
        idx = np.digitize(z[keep], edges) - 1
        med = [np.median(d[keep][idx == b]) if np.count_nonzero(idx == b) >= 10
               else np.nan for b in range(len(edges) - 1)]
        centres = 0.5 * (edges[:-1] + edges[1:])
        ax.plot(centres, med, lw=2.0, color=INK, solid_capstyle='round')
        z_ref = np.linspace(0.05, 14, 200)
        ax.plot(z_ref, time_to_z0_myr(z_ref), lw=1.0, color=INK_SOFT, ls=(0, (4, 3)))
        ax.set_yscale('log')
        ax.set_xlim(0, 14)
        ax.set_title(SHORT[run], color=INK)
        ax.set_xlabel('merger redshift')
        ax.grid(True, color=GRID, lw=0.5, alpha=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('strict window [Myr]')
    fig.suptitle('Early mergers sit in busy chains, so their windows are short'
                 '   (black: median per unit redshift;  dashed: all the time left to $z=0$)',
                 fontsize=10.5, y=1.04, color=INK)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'kt_window_vs_redshift.{ext}'),
                    bbox_inches='tight', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', nargs='*', default=REPOSITIONING_RUNS)
    parser.add_argument('--data-dir', default='Data')
    parser.add_argument('--fig-dir', default='Figures')
    args = parser.parse_args()
    os.makedirs(args.fig_dir, exist_ok=True)

    data = {}
    for run in args.runs:
        print(f'loading {run} ...', flush=True)
        data[run] = load_run(run, args.data_dir)
    figure_tracks(args.runs, data, args.fig_dir)
    print('wrote kt_tracks_by_run')
    figure_durations(args.runs, data, args.fig_dir)
    print('wrote kt_window_durations')
    figure_duration_vs_redshift(args.runs, data, args.fig_dir)
    print('wrote kt_window_vs_redshift')


if __name__ == '__main__':
    main()
