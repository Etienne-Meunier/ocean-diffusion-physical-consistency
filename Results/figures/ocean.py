"""Oceanographic quantities of the paper, computed from physical fields on a DINO NEMO grid (`loading.Grid`).

Nothing here reads files: the functions take the fields (xarray Datasets of `toce` [°C], `soce` [g kg-1] on the T
points, NaN on land, or numpy arrays) and the grid, and return numpy arrays or DataArrays. FIGURES.md gives the
equations; the notation follows the paper: T conservative temperature, S absolute salinity, V_{i,j,k} = e1t e2t e3t
the volume of the T cell (i, j, k), k increasing downward.

Equation of state. sigma_0 = rho(S, T, p = 0) - 1000 is the potential density referenced at the surface of the NEMO
TEOS-10 polynomial (Roquet et al. 2015, the EOS of DINO): `metrics.get_density_at_surface` of
`Results/analysis_scripts/metrics.py`, used for the sections, clusters, isopycnals, mixed layer depth and RMSE. It is
not what the increasing density constraint acts on: the constraint compares adjacent parcels brought to the depth of
their interface (`get_density_at_depth_tensor`, `Diffusion_Model/pipelines/State.py`). The stability metric, the N^2
error, uses the full TEOS-10 of the Gibbs SeaWater toolbox (`gsw.Nsquared`), also at the pressure of the interface.
"""
import numpy as np
import xarray as xr
from sklearn.cluster import KMeans

from metrics import get_density_at_surface

CHANNEL = (-65., -45.)          # [°N], latitudes of the re-entrant channel of the DINO configuration (T points)
FIELDS = ('toce', 'soce')
BOX_DEPTH, BOX_TOP, BOX_LAT = 1500., 500., 30.   # [m], [m], [°]: Deep Water and Bottom Water boxes
N_CLUSTERS = 5
MLD_ZREF, MLD_DSIGMA = 10., 0.03  # [m], [kg m-3]: density threshold criterion of de Boyer Montégut et al. (2004)


# --- density -----------------------------------------------------------------------------------------------------

def sigma0(t, s):
    """Potential density anomaly sigma_0 = rho(S, T, p=0) - 1000 [kg m-3] of conservative temperature `t` [°C] and
    absolute salinity `s` [g kg-1], numpy arrays or DataArrays of any (equal) shape; no masking."""
    return get_density_at_surface(t, s, np.ones(())) - 1000


def sigma0_field(ds, grid):
    """sigma_0 [kg m-3] (float64) of the toce, soce of `ds` on the T cells of `grid`, NaN on land.

    The cast to float64 matters: rho is ~1027, and in float32 its last digit is ~1e-4 kg m-3, which turns the tiny
    vertical density differences of near-homogeneous columns into exact ties."""
    return sigma0(ds.toce.astype(np.float64), ds.soce.astype(np.float64)).where(grid.mask.tmask == 1)


def cell_volume(grid, e3t=None):
    """Volume V = e1t e2t e3t [m3] of the T cells of `grid`, 0 on land (z_c, y_c, x_c, plus the dimensions of `e3t`).
    `e3t` defaults to the rest-state thickness e3t_0; pass the time-varying e3t of NEMO outputs for a posteriori
    states."""
    mask = grid.mask
    e3t = mask.e3t_0 if e3t is None else e3t
    return (mask.e1t * mask.e2t * e3t).where(mask.tmask == 1.0, 0.).transpose(*e3t.dims)


def zonal_mean(var, volume):
    """Volume-weighted zonal mean of `var` along x_c over its non-NaN cells, sum_i V var / sum_i V; NaN on rows with
    no ocean cell."""
    return (var * volume).sum('x_c') / volume.where(var.notnull()).sum('x_c')


def zonal_sections(ds, grid):
    """Volume-weighted zonal mean of sigma_0 of every member of `ds` (1° states): numpy (member, z - 1, y) [kg m-3],
    the deepest level (land everywhere on the 1° grid) dropped, NaN where a row has no ocean."""
    section = zonal_mean(sigma0_field(ds, grid), cell_volume(grid))
    return section.transpose('member', 'z_c', 'y_c').values[:, :-1]


def channel_profile(section, lat):
    """Mean over the CHANNEL latitudes (lat in [-65, -45[) of a (depth, lat) section, NaN on levels with no ocean
    there: numpy (depth,)."""
    return np.nanmean(section[:, (lat >= CHANNEL[0]) & (lat < CHANNEL[1])], axis=1)


def brunt_vaisala(ds, grid):
    """Squared buoyancy frequency N^2 [s-2] of every member of `ds` at the interface between the levels k and k + 1,
    TEOS-10 `gsw.Nsquared` of (S, T) with the pressure `gsw.p_from_z` of the T-point depths gdept_0: numpy (member,
    z - 1, y, x), NaN where either cell is land."""
    import gsw
    tmask = grid.tmask()
    z = grid.mask.gdept_0.transpose('z_c', 'y_c', 'x_c').values.astype(np.float64)
    lat = grid.mask.gphit.transpose('y_c', 'x_c').values.astype(np.float64)
    t = np.where(tmask, ds.toce.transpose('member', 'z_c', 'y_c', 'x_c').values.astype(np.float64), 0.)
    s = np.where(tmask, ds.soce.transpose('member', 'z_c', 'y_c', 'x_c').values.astype(np.float64), 35.)
    n2, _ = gsw.Nsquared(SA=s, CT=t, p=gsw.p_from_z(-z, lat), lat=lat, axis=1)
    return np.where(tmask[:-1] & tmask[1:], n2, np.nan)


def n2_error(ds, grid):
    """N^2 error [%] of every member of `ds`: percentage of the ocean volume lying right under a statically unstable
    interface (N^2 < 0), each unstable interface counted with the volume V_{i,j,k+1} of its lower cell, both sums over
    the pairs of vertically adjacent ocean cells (paper eq. n2_error). numpy (member,)."""
    n2 = brunt_vaisala(ds, grid)
    volume = cell_volume(grid).transpose('z_c', 'y_c', 'x_c').values[1:]
    volume = np.where(np.isfinite(n2), volume[None], 0.)
    return 100 * ((n2 < 0) * volume).sum(axis=(1, 2, 3)) / volume.sum(axis=(1, 2, 3))


def n2_sections(ds, grid):
    """Zonal mean of N^2 (`brunt_vaisala`) of every member of `ds` over the wet interfaces of each row, weighted by
    the volume of the lower cell: numpy (member, z - 1, y) [s-2], NaN where no interface of the row is wet."""
    n2 = brunt_vaisala(ds, grid)
    volume = cell_volume(grid).transpose('z_c', 'y_c', 'x_c').values[1:]
    w = np.where(np.isfinite(n2), volume[None], 0.)
    total = w.sum(axis=-1)
    return np.where(total > 0, np.nansum(n2 * w, axis=-1) / np.where(total > 0, total, 1), np.nan)


# --- level means and box metrics ---------------------------------------------------------------------------------

def basin_mean(field, grid):
    """Area-weighted (e1t e2t) mean of `field` over the ocean cells of each level (`xgcm.Grid.average` over X and Y,
    NaN cells left out): DataArray with the dimensions of `field` but y_c, x_c."""
    return grid.xgrid.average(field, ['X', 'Y'])


def basin_mean_sigma0(ds, grid):
    """Area-weighted mean of sigma_0 over the ocean cells of each level, for every member of `ds`: numpy
    (member, z - 1), the deepest level dropped."""
    area = (grid.mask.e1t * grid.mask.e2t).where(grid.mask.tmask == 1)
    s = sigma0_field(ds, grid)
    return ((s * area).sum(['y_c', 'x_c']) / area.sum(['y_c', 'x_c'])).values[:, :-1]


def box_masks(grid):
    """Deep Water and Bottom Water boxes of the T cells of `grid` from their depth gdept_0 and latitude gphit:
    {'DW': 500 m < depth < 1500 m and |lat| < 30°, 'BW': depth >= 1500 m or |lat| >= 30°}, boolean DataArrays
    (z_c, y_c, x_c); land is left to the volume weights."""
    lat, depth = np.abs(grid.mask.gphit), grid.mask.gdept_0
    return {'BW': ~((depth < BOX_DEPTH) & (lat < BOX_LAT)),
            'DW': (depth > BOX_TOP) & (depth < BOX_DEPTH) & (lat < BOX_LAT)}


def box_means(ds, grid):
    """Volume-weighted mean of T and S over each box of `box_masks`, for every member of `ds`: {(box, field): numpy
    (member,)}, box in ('BW', 'DW'), field in FIELDS."""
    volume = cell_volume(grid)
    return {(b, f): ds[f].weighted(volume.where(box, 0.)).mean(('z_c', 'y_c', 'x_c')).values
            for b, box in box_masks(grid).items() for f in FIELDS}


# --- water masses: T-S distributions and clusters ------------------------------------------------------------------

def ocean_ts(ds, grid):
    """T and S of the ocean cells of every member of `ds`, each cell once: numpy float64 (member, n_ocean, 2)."""
    ocean = grid.tmask()
    return np.stack([ds.toce.values[:, ocean], ds.soce.values[:, ocean]], -1).astype(np.float64)


def quantiles(values, n_quantiles=1000):
    """Quantiles of `values` along the last axis at the probabilities p_i = (i - 1/2) / n_quantiles: numpy
    (..., n_quantiles) (the leading axis first for a 2D input)."""
    return np.quantile(values, (np.arange(n_quantiles) + 0.5) / n_quantiles, axis=-1).T


def sliced_wasserstein(data, n_directions=64):
    """Sliced Wasserstein-1 distance to the pooled (T, S) distribution of the reference states `data` (state, cell, 2):
    returns the function ts (member, cell, 2) -> numpy (member,).

    T and S are divided by their standard deviation over the pooled reference; each state is projected on
    `n_directions` unit vectors u_m = (cos theta_m, sin theta_m), theta_m = (m - 1) pi / n_directions, and the 1D
    distance of each projection, the mean absolute difference of the quantile functions (`quantiles`), is averaged
    over the directions (paper eq. sliced_w1)."""
    angles = np.pi * np.arange(n_directions) / n_directions
    pooled = data.reshape(-1, 2)
    directions = np.stack([np.cos(angles), np.sin(angles)]) / pooled.std(0)[:, None]
    reference = quantiles((pooled @ directions).T)
    return lambda ts: np.stack([np.abs(quantiles((m @ directions).T) - reference).mean() for m in ts])


def ts_histogram(ts, t_edges, s_edges):
    """Fraction of the cells of the pooled members of `ts` (member, cell, 2) in each (T, S) bin: numpy (t, s)."""
    h = np.histogram2d(ts[..., 0].ravel(), ts[..., 1].ravel(), bins=[t_edges, s_edges])[0]
    return h / h.sum()


def ts_volume_histograms(fields, region, volume, t_edges, s_edges):
    """Fraction of the volume of `region` (z, y, x bool) in each (T, S) bin, per member of the numpy `fields`
    {'toce', 'soce': (member, z, y, x)}; values outside the edges fall in the edge bins: numpy (member, t, s)."""
    t = np.clip(fields['toce'][:, region], t_edges[0], t_edges[-1] - 1e-6)
    s = np.clip(fields['soce'][:, region], s_edges[0], s_edges[-1] - 1e-6)
    w = volume[region] / volume[region].sum()
    return np.stack([np.histogram2d(tb, sb, bins=[t_edges, s_edges], weights=w)[0] for tb, sb in zip(t, s)])


def ts_profiles(fields, tmask):
    """(T, S) profile of every water column of the numpy `fields` {'toce', 'soce': (member, z, y, x)}: float64
    (member, y, x, 2 z), T then S, the levels below the bottom (tmask (z, y, x) bool) filled with the deepest ocean
    value so that shallow columns are compared on their own water, NaN on land."""
    profiles = []
    for f in FIELDS:
        v = np.where(tmask[None], fields[f], np.nan)
        for k in range(1, v.shape[1]):
            v[:, k] = np.where(tmask[k][None], v[:, k], v[:, k - 1])
        profiles.append(np.moveaxis(v, 1, -1))
    return np.concatenate(profiles, axis=-1).astype(np.float64)


class ProfileClusters:
    """k-means (N_CLUSTERS, 10 initialisations, seed 0) of the (T, S) profiles (`ts_profiles`) of the columns of a
    reference batch, T and S each divided by their standard deviation over the reference columns; clusters numbered
    1 to N_CLUSTERS by increasing surface sigma_0 of their centre.

    fields: numpy {'toce', 'soce': (member, z, y, x)} of the reference batch; tmask: (z, y, x) bool.
    `centres`: (N_CLUSTERS, 2 z) centre profiles, T then S, in cluster order.
    """

    def __init__(self, fields, tmask):
        self.tmask, self.nz = tmask, tmask.shape[0]
        x = ts_profiles(fields, tmask)[:, tmask[0]]
        self.scale = np.repeat([np.nanstd(x[..., :self.nz]), np.nanstd(x[..., self.nz:])], self.nz)
        self.km = KMeans(N_CLUSTERS, n_init=10, random_state=0).fit(x.reshape(-1, 2 * self.nz) / self.scale)
        centres = self.km.cluster_centers_ * self.scale
        order = np.argsort(sigma0(centres[:, 0], centres[:, self.nz]))
        self.rank = np.empty(N_CLUSTERS, int)
        self.rank[order] = np.arange(N_CLUSTERS)
        self.centres = centres[order]

    def labels(self, fields):
        """Cluster (nearest centre) of every column of `fields`: uint8 (member, y, x), 0 on land."""
        x = ts_profiles(fields, self.tmask)
        ocean = self.tmask[0]
        out = np.zeros(x.shape[:3], 'u1')
        out[:, ocean] = self.rank[self.km.predict(x[:, ocean].reshape(-1, 2 * self.nz) / self.scale)].reshape(
            x.shape[0], -1) + 1
        return out

    def mean_profiles(self, fields, labels):
        """Mean (T, S) profile of the ocean cells of each member in each cluster of `labels`: float32 (member,
        N_CLUSTERS, 2, z - 1), deepest level dropped, NaN where the cluster has no ocean cell at that level; and the
        number of columns of each member in each cluster, (member, N_CLUSTERS)."""
        b, nz = labels.shape[0], self.nz - 1
        means = np.full((b, N_CLUSTERS, 2, nz), np.nan, '<f4')
        counts = np.zeros((b, N_CLUSTERS), int)
        for i in range(b):
            for k in range(N_CLUSTERS):
                columns = labels[i] == k + 1
                counts[i, k] = columns.sum()
                if not counts[i, k]:
                    continue
                ocean = self.tmask[:nz, columns]
                n = ocean.sum(axis=1)
                for j, f in enumerate(FIELDS):
                    v = np.where(ocean, fields[f][i, :nz][:, columns], 0.)
                    means[i, k, j] = np.where(n > 0, v.sum(axis=1) / np.maximum(n, 1), np.nan)
        return means, counts


class LevelClusters:
    """k-means (`k` clusters, 10 initialisations, seed 0) of the (T, S) of the ocean cells of each level of `levels`,
    one fit per level, on the anomalies to the basin mean of a reference batch, T and S each divided by their standard
    deviation over the reference cells of that level. Clusters are numbered 1 to k by increasing sigma_0 of their
    centre plus the reference mean of the level.

    anom: {field: (member, z, y, x)} anomalies of FIELDS, NaN on land; tmask: (z, y, x) bool; levels: level indices;
    level_mean: {field: (z,)} the reference means added back to the centres to order them.
    """

    def __init__(self, anom, tmask, levels, level_mean, k=N_CLUSTERS):
        self.tmask, self.levels, self.k = tmask[levels], levels, k
        self.km, self.scale, self.rank = [], [], []
        for kz in levels:
            x = np.stack([anom[f][:, kz][:, tmask[kz]].ravel() for f in FIELDS], axis=1).astype(np.float64)
            scale = x.std(axis=0)
            km = KMeans(k, n_init=10, random_state=0).fit(x / scale)
            centres = km.cluster_centers_ * scale
            rank = np.empty(k, int)
            rank[np.argsort(sigma0(centres[:, 0] + level_mean['toce'][kz], centres[:, 1] + level_mean['soce'][kz]))] = \
                np.arange(k)
            self.km.append(km)
            self.scale.append(scale)
            self.rank.append(rank)

    def labels(self, values):
        """Cluster of the cells of the anomalies {field: (member, len(levels), y, x)}: uint8, same shape, 0 on land."""
        b = values[FIELDS[0]].shape[0]
        out = np.zeros((b, *self.tmask.shape), 'u1')
        for i in range(len(self.levels)):
            m = self.tmask[i]
            x = np.stack([values[f][:, i][:, m].ravel() for f in FIELDS], axis=1).astype(np.float64)
            out[:, i][:, m] = (self.rank[i][self.km[i].predict(x / self.scale[i])] + 1).reshape(b, -1)
        return out


# --- a posteriori diagnostics (1/4° NEMO outputs) ------------------------------------------------------------------

def column_drift(T, initial, grid):
    """Drift of every water column: RMSE over depth of the temperature of each output of `T` (XIOS T_3D Dataset,
    toce and e3t (t, z_c, y_c, x_c)) to the initial temperature `initial` (z_c, y_c, x_c), weighted by the layer
    thicknesses e3t of the output,

        d(i, j, t) = sqrt( sum_k e3t (T - T_init)^2 / sum_k e3t ),

    averaged over the outputs of `T`: DataArray (y_c, x_c) [°C], NaN on land columns."""
    e3t = T.e3t.where(grid.mask.tmask == 1.0, 0.)
    return np.sqrt(((T.toce - initial) ** 2).weighted(e3t).mean('z_c')).mean('t')


def zonal_sigma0_section(T, grid):
    """Zonal mean sigma_0 section (z_c, y_c) [kg m-3] of the NEMO T output(s) `T` (toce, soce, e3t), weighted by the
    cell volumes with the output's own e3t."""
    return zonal_mean(sigma0_field(T, grid), cell_volume(grid, T.e3t))


def overturning(V, grid):
    """Depth-space meridional overturning stream function of the time-mean V output `V` (voce_e3v (t, z_c, y_f,
    x_c), the XIOS mean of the thickness-weighted velocity v e3v):

        psi(y, z_k) = sum_{k' <= k} sum_i <v e3v>_{i,j,k'} e1v_{i,j} / 1e6,

    the northward transport above the bottom of level k, cumulated from the surface: DataArray (z_c, y_f) [Sv], NaN on
    the levels with no wet V point along the row."""
    transport = (V.voce_e3v * grid.domain.e1v).mean('t')
    psi = transport.sum('x_c').cumsum('z_c') / 1e6
    return psi.where(grid.mask.vmask.any('x_c')).transpose('z_c', 'y_f')


def mixed_layer_depth(sigma, tmask, depth, zref=MLD_ZREF, dsigma=MLD_DSIGMA):
    """Mixed layer depth [m] of every water column of the sigma_0 fields `sigma` (member, z, y, x): the depth where
    sigma_0 first exceeds its value at `zref` (linearly interpolated between the levels around it) by `dsigma`,
    linearly interpolated between the two levels around that crossing, at or below the level of `zref` (paper eqs.
    mld_target, mld); the depth of the deepest ocean level if it is never reached. tmask (z, y, x) bool, depth (z,) the
    T-level depths. numpy (member, y, x), NaN on land."""
    k1 = int(np.searchsorted(depth, zref))
    w = (zref - depth[k1 - 1]) / (depth[k1] - depth[k1 - 1])
    target = (1 - w) * sigma[:, k1 - 1] + w * sigma[:, k1] + dsigma
    above = (sigma > target[:, None]) & tmask[None]
    above[:, :k1] = False
    reached = above.any(axis=1)
    k = above.argmax(axis=1).clip(min=1)
    take = lambda a, kk: np.take_along_axis(a, kk[:, None], axis=1)[:, 0]
    s0, s1 = take(sigma, k - 1), take(sigma, k)
    frac = np.clip((target - s0) / np.where(s1 != s0, s1 - s0, 1), 0, 1)
    mld = depth[k - 1] + frac * (depth[k] - depth[k - 1])
    bottom = depth[(tmask.sum(axis=0) - 1).clip(min=0)]
    return np.where(tmask[0], np.where(reached, mld, bottom), np.nan)


def hemisphere_mld(mld, lat, area, ocean, polar_lat=45.):
    """Area mean and deepest value of the MLD map `mld` (y, x) over the ocean columns `ocean` (y, x bool) of each
    hemisphere (T-point latitude `lat` (y, x) > 0 or < 0), all of them ('all') or those with |lat| >= `polar_lat`
    ('polar45'), area weights `area` (y, x): {(side, variant, 'mean' | 'max'): float}, NaN for a region with no
    ocean."""
    out = {}
    for side, in_side in (('north', lat > 0), ('south', lat < 0)):
        for variant, region in (('all', in_side), ('polar45', in_side & (np.abs(lat) >= polar_lat))):
            region = region & ocean
            empty = not region.any()
            out[side, variant, 'mean'] = np.nan if empty else float(np.nansum(mld[region] * area[region])
                                                                     / area[region].sum())
            out[side, variant, 'max'] = np.nan if empty else float(np.nanmax(mld[region]))
    return out
