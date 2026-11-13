"""Minimal Eddington-ratio sampler.

Draws lambda_Edd by resampling the BRAHMA BH particles that live in the same
(log10 M_BH, z) bin as the query.  No fitting, no parametric assumptions.
"""
import numpy as np


class EddingtonSampler:
    """Bin the particles in (log10 M_BH, z); draw one at random from the matching bin.

    Sparse bins are redirected to the nearest bin in mass AT THE SAME REDSHIFT that
    holds at least `min_count` particles.  Massive binaries therefore clamp to the
    heaviest well-sampled BHs rather than to the global pool, which in BRAHMA is
    dominated by un-grown seeds ~3 dex lighter and would understate lambda badly.
    """

    def __init__(self, loglam, logM, z, dm=0.5, dz=0.5, min_count=30, z_edges=None):
        loglam, logM, z = (np.ravel(np.asarray(a, float)) for a in (loglam, logM, z))
        ok = np.isfinite(loglam) & np.isfinite(logM) & np.isfinite(z)
        loglam, logM, z = loglam[ok], logM[ok], z[ok]

        self.min_count = int(min_count)
        self.m_edges = np.arange(np.floor(logM.min() / dm) * dm, logM.max() + dm, dm)

        # Snapshot-pooled data carries only a handful of distinct redshifts.  Uniform dz
        # bins would then be mostly empty, and a query landing between two snapshots would
        # be redirected in mass for no reason.  Bin at the midpoints instead, so every
        # query maps to its nearest snapshot.
        zu = np.unique(z)
        if z_edges is not None:
            self.z_edges = np.asarray(z_edges, float)
        elif zu.size <= 64:
            self.z_edges = np.concatenate(([zu[0]], 0.5 * (zu[:-1] + zu[1:]), [zu[-1]]))
        else:
            self.z_edges = np.arange(0.0, z.max() + dz, dz)
        self.nm, self.nz = len(self.m_edges) - 1, len(self.z_edges) - 1

        im, iz = self.bin_index(logM, z)
        jb = im * self.nz + iz
        order = np.argsort(jb, kind="stable")
        self._lam = loglam[order]
        off = np.searchsorted(jb[order], np.arange(self.nm * self.nz + 1))
        self._build_donors(off)

    def _build_donors(self, off):
        """Map every (mass, z) cell to the contiguous slice of `_lam` it resamples."""
        start, stop = off[:-1].reshape(self.nm, self.nz), off[1:].reshape(self.nm, self.nz)
        count = stop - start
        self._dstart = np.zeros((self.nm, self.nz), int)
        self._dstop = np.zeros((self.nm, self.nz), int)
        self._dlevel = np.zeros((self.nm, self.nz), np.int8)
        self._donor_mass = np.zeros((self.nm, self.nz), int)

        for j in range(self.nz):
            good = np.flatnonzero(count[:, j] >= self.min_count)
            for i in range(self.nm):
                if count[i, j] >= self.min_count:                      # own cell
                    src, lvl = i, 0
                elif good.size:                                        # nearest mass, same z
                    src, lvl = int(good[np.argmin(np.abs(good - i))]), 1
                else:                                                  # whole snapshot
                    src, lvl = None, 2
                if src is None:
                    self._dstart[i, j], self._dstop[i, j] = start[0, j], stop[-1, j]
                    self._donor_mass[i, j] = -1
                else:
                    self._dstart[i, j], self._dstop[i, j] = start[src, j], stop[src, j]
                    self._donor_mass[i, j] = src
                self._dlevel[i, j] = lvl

        # A z column with no populated mass bin at all leaves an empty slice; fall back
        # to the global pool so `draw` can never index an empty range.
        empty = self._dstop <= self._dstart
        self._dstart[empty], self._dstop[empty] = 0, self._lam.size
        self._dlevel[empty], self._donor_mass[empty] = 2, -1

    def bin_index(self, logM, z):
        """(mass-bin, z-bin) index of each query -- the same assignment `draw` uses.

        Queries outside the grid clamp to the edge bin.  Use this instead of
        re-deriving bin membership from the edges, which mishandles the top edge.
        """
        lm, zq = np.broadcast_arrays(np.asarray(logM, float), np.asarray(z, float))
        return (np.clip(np.digitize(lm, self.m_edges) - 1, 0, self.nm - 1),
                np.clip(np.digitize(zq, self.z_edges) - 1, 0, self.nz - 1))

    def draw(self, logM, z, rng=None, return_log=False):
        """Sample lambda_Edd at each (log10 M_BH, z).  Inputs broadcast together."""
        rng = np.random.default_rng() if rng is None else rng
        im, iz = self.bin_index(logM, z)
        s, e = self._dstart[im, iz], self._dstop[im, iz]
        out = self._lam[s + (rng.random(s.shape) * (e - s)).astype(int)]
        out = out if return_log else 10.0**out
        return out if out.shape else out[()]

    def pool_level(self, logM, z):
        """0 = own (M,z) bin, 1 = nearest mass bin at same z, 2 = whole-snapshot pool."""
        im, iz = self.bin_index(logM, z)
        return self._dlevel[im, iz]

    def pool_size(self, logM, z):
        """Number of distinct particles backing each query.

        This -- not the number of draws -- is the effective sample size of anything
        drawn here, so it is what any goodness-of-fit threshold must be built from.
        """
        im, iz = self.bin_index(logM, z)
        return self._dstop[im, iz] - self._dstart[im, iz]

    def donor_mass(self, logM, z):
        """Centre of the mass bin actually resampled (NaN if the whole snapshot was used).

        Compare against the query mass to see how far a heavy binary was clamped.
        """
        im, iz = self.bin_index(logM, z)
        src = self._donor_mass[im, iz]
        mc = 0.5 * (self.m_edges[:-1] + self.m_edges[1:])
        return np.where(src >= 0, mc[np.clip(src, 0, self.nm - 1)], np.nan)

    def quantiles(self, logM, z, levels=(0.16, 0.50, 0.84), n=4000, rng=None):
        """Empirical quantiles of lambda at one (logM, z) -- for sanity plots."""
        s = self.draw(np.full(n, logM), np.full(n, z), rng=rng)
        return np.quantile(s, levels)

    def save(self, path):
        np.savez_compressed(path, lam=self._lam, dstart=self._dstart, dstop=self._dstop,
                            dlevel=self._dlevel, donor_mass=self._donor_mass,
                            m_edges=self.m_edges, z_edges=self.z_edges,
                            min_count=self.min_count)
        return path

    @classmethod
    def load(cls, path):
        d = np.load(path)
        self = cls.__new__(cls)
        self._lam = d["lam"]
        self._dstart, self._dstop = d["dstart"], d["dstop"]
        self._dlevel, self._donor_mass = d["dlevel"], d["donor_mass"]
        self.m_edges, self.z_edges = d["m_edges"], d["z_edges"]
        self.nm, self.nz = len(self.m_edges) - 1, len(self.z_edges) - 1
        self.min_count = int(d["min_count"])
        return self
