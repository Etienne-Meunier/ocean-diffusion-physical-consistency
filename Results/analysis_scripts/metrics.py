"""NEMO TEOS-10 polynomial equation of state (Roquet et al. 2015, the 75-term EOS of DINO).
On numpy/xarray arrays, `get_density_at_surface` is the potential density referenced at the surface (sigma_0) of the
figures and of the a posteriori selection. On torch tensors (`Diffusion_Model/pipelines/State.py`),
`get_density_at_depth_tensor` brings parcels to a given depth, for the locally referenced (in situ) density step of the
increasing density constraint, and `get_density_at_surface_tensor` is its value at depth 0, for the mean density
constraint. Run as a script, it writes the mean density profile of the training set `mean_density_train.txt` read by
the mean density constraints (`Diffusion_Model/pipelines/losses.py`).
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr



def get_density_at_surface(thetao, so, tmask):
    """
    Compute potential density referenced at the surface.

    Parameters:
        thetao (numpy.array) : Temperature array - (t,z,y,x).
        so (numpy.array)     : Salinity array    - (t,z,y,x).
        tmask (numpy.array)  : Mask array        - (t,z,y,x).

    Returns:
        tuple: A tuple containing:
            array: Potential density referenced at the surface.
    """
    rdeltaS = 32.0
    r1_S0 = 0.875 / 35.16504
    r1_T0 = 1.0 / 40.0
    r1_Z0 = 1.0e-4

    EOS000 = 8.0189615746e02
    EOS100 = 8.6672408165e02
    EOS200 = -1.7864682637e03
    EOS300 = 2.0375295546e03
    EOS400 = -1.2849161071e03
    EOS500 = 4.3227585684e02
    EOS600 = -6.0579916612e01
    EOS010 = 2.6010145068e01
    EOS110 = -6.5281885265e01
    EOS210 = 8.1770425108e01
    EOS310 = -5.6888046321e01
    EOS410 = 1.7681814114e01
    EOS510 = -1.9193502195
    EOS020 = -3.7074170417e01
    EOS120 = 6.1548258127e01
    EOS220 = -6.0362551501e01
    EOS320 = 2.9130021253e01
    EOS420 = -5.4723692739
    EOS030 = 2.1661789529e01
    EOS130 = -3.3449108469e01
    EOS230 = 1.9717078466e01
    EOS330 = -3.1742946532
    EOS040 = -8.3627885467
    EOS140 = 1.1311538584e01
    EOS240 = -5.3563304045
    EOS050 = 5.4048723791e-01
    EOS150 = 4.8169980163e-01
    EOS060 = -1.9083568888e-01
    EOS001 = 1.9681925209e01
    EOS101 = -4.2549998214e01
    EOS201 = 5.0774768218e01
    EOS301 = -3.0938076334e01
    EOS401 = 6.6051753097
    EOS011 = -1.3336301113e01
    EOS111 = -4.4870114575
    EOS211 = 5.0042598061
    EOS311 = -6.5399043664e-01
    EOS021 = 6.7080479603
    EOS121 = 3.5063081279
    EOS221 = -1.8795372996
    EOS031 = -2.4649669534
    EOS131 = -5.5077101279e-01
    EOS041 = 5.5927935970e-01
    EOS002 = 2.0660924175
    EOS102 = -4.9527603989
    EOS202 = 2.5019633244
    EOS012 = 2.0564311499
    EOS112 = -2.1311365518e-01
    EOS022 = -1.2419983026
    EOS003 = -2.3342758797e-02
    EOS103 = -1.8507636718e-02
    EOS013 = 3.7969820455e-01

    zt = thetao * r1_T0  # temperature
    zs = np.sqrt(np.abs(so + rdeltaS) * r1_S0)  # square root salinity
    ztm = tmask.squeeze()

    zn3 = EOS013 * zt + EOS103 * zs + EOS003
    zn2 = (
        (EOS022 * zt + EOS112 * zs + EOS012) * zt + (EOS202 * zs + EOS102) * zs + EOS002
    )
    zn1 = (
        (
            (
                (EOS041 * zt + EOS131 * zs + EOS031) * zt
                + (EOS221 * zs + EOS121) * zs
                + EOS021
            )
            * zt
            + ((EOS311 * zs + EOS211) * zs + EOS111) * zs
            + EOS011
        )
        * zt
        + (((EOS401 * zs + EOS301) * zs + EOS201) * zs + EOS101) * zs
        + EOS001
    )
    zn0 = (
        (
            (
                (
                    (
                        (EOS060 * zt + EOS150 * zs + EOS050) * zt
                        + (EOS240 * zs + EOS140) * zs
                        + EOS040
                    )
                    * zt
                    + ((EOS330 * zs + EOS230) * zs + EOS130) * zs
                    + EOS030
                )
                * zt
                + (((EOS420 * zs + EOS320) * zs + EOS220) * zs + EOS120) * zs
                + EOS020
            )
            * zt
            + ((((EOS510 * zs + EOS410) * zs + EOS310) * zs + EOS210) * zs + EOS110)
            * zs
            + EOS010
        )
        * zt
        + (
            ((((EOS600 * zs + EOS500) * zs + EOS400) * zs + EOS300) * zs + EOS200) * zs
            + EOS100
        )
        * zs
        + EOS000
    )
    rhop = zn0 * ztm  # potential density referenced at the surface
    return rhop


def get_density_at_surface_tensor(thetao, so, tmask=None):
    """
    Compute potential density referenced at the surface using PyTorch tensors, `get_density_at_depth_tensor` at depth 0.

    Parameters:
        thetao (torch.Tensor): Temperature tensor - (t, z, y, x).
        so (torch.Tensor): Salinity tensor - (t, z, y, x).
        tmask (torch.Tensor): Mask tensor - (t, z, y, x).

    Returns:
        torch.Tensor: Potential density referenced at the surface.
    """
    return get_density_at_depth_tensor(thetao, so, depth=0.0, tmask=tmask)

def get_density_at_depth_tensor(thetao, so, depth, tmask=None):
    """
    Density of the parcels (thetao, so) brought to `depth`, NEMO TEOS-10 polynomial (eosbn2.F90) using PyTorch tensors :
        rho = ((zn3 zh + zn2) zh + zn1) zh + zn0,   zh = depth * 1e-4.
    The pressure-only term r0(z) of the polynomial is omitted : it cancels in the difference of two parcels at the same
    depth and is zero at the surface, so the value is the full in-situ density only at depth 0.

    Parameters:
        thetao (torch.Tensor): Temperature tensor - (t, z, y, x).
        so (torch.Tensor): Salinity tensor - (t, z, y, x).
        depth (float or torch.Tensor): reference depth (m, positive downward), broadcastable against (t, z, y, x),
            e.g. a scalar or a (z, y, x) tensor.
        tmask (torch.Tensor): Mask tensor - (t, z, y, x).

    Returns:
        torch.Tensor: Density at `depth` without r0(z) - (t, z, y, x).
    """
    if tmask is None : 
        tmask = torch.ones_like(thetao)

    # Constants
    rdeltaS = 32.0
    r1_S0 = 0.875 / 35.16504
    r1_T0 = 1.0 / 40.0

    # EOS coefficients
    EOS000 = 8.0189615746e02
    EOS100 = 8.6672408165e02
    EOS200 = -1.7864682637e03
    EOS300 = 2.0375295546e03
    EOS400 = -1.2849161071e03
    EOS500 = 4.3227585684e02
    EOS600 = -6.0579916612e01
    EOS010 = 2.6010145068e01
    EOS110 = -6.5281885265e01
    EOS210 = 8.1770425108e01
    EOS310 = -5.6888046321e01
    EOS410 = 1.7681814114e01
    EOS510 = -1.9193502195
    EOS020 = -3.7074170417e01
    EOS120 = 6.1548258127e01
    EOS220 = -6.0362551501e01
    EOS320 = 2.9130021253e01
    EOS420 = -5.4723692739
    EOS030 = 2.1661789529e01
    EOS130 = -3.3449108469e01
    EOS230 = 1.9717078466e01
    EOS330 = -3.1742946532
    EOS040 = -8.3627885467
    EOS140 = 1.1311538584e01
    EOS240 = -5.3563304045
    EOS050 = 5.4048723791e-01
    EOS150 = 4.8169980163e-01
    EOS060 = -1.9083568888e-01
    EOS001 = 1.9681925209e01
    EOS101 = -4.2549998214e01
    EOS201 = 5.0774768218e01
    EOS301 = -3.0938076334e01
    EOS401 = 6.6051753097
    EOS011 = -1.3336301113e01
    EOS111 = -4.4870114575
    EOS211 = 5.0042598061
    EOS311 = -6.5399043664e-01
    EOS021 = 6.7080479603
    EOS121 = 3.5063081279
    EOS221 = -1.8795372996
    EOS031 = -2.4649669534
    EOS131 = -5.5077101279e-01
    EOS041 = 5.5927935970e-01
    EOS002 = 2.0660924175
    EOS102 = -4.9527603989
    EOS202 = 2.5019633244
    EOS012 = 2.0564311499
    EOS112 = -2.1311365518e-01
    EOS022 = -1.2419983026
    EOS003 = -2.3342758797e-02
    EOS103 = -1.8507636718e-02
    EOS013 = 3.7969820455e-01

    # Tensor computations
    zt = thetao * r1_T0  # temperature
    zs = torch.sqrt(torch.abs(so + rdeltaS) * r1_S0)  # square root salinity
    ztm = tmask.squeeze()

    

    zn3 = EOS013 * zt + EOS103 * zs + EOS003
    zn2 = ((EOS022 * zt + EOS112 * zs + EOS012) * zt + (EOS202 * zs + EOS102) * zs + EOS002)
    zn1 = (((((EOS041 * zt + EOS131 * zs + EOS031) * zt + (EOS221 * zs + EOS121) * zs + EOS021) * zt
            + ((EOS311 * zs + EOS211) * zs + EOS111) * zs + EOS011) * zt
            + (((EOS401 * zs + EOS301) * zs + EOS201) * zs + EOS101) * zs + EOS001))
    zn0 = (
        (
            (
                (
                    (
                        (EOS060 * zt + EOS150 * zs + EOS050) * zt
                        + (EOS240 * zs + EOS140) * zs
                        + EOS040
                    )
                    * zt
                    + ((EOS330 * zs + EOS230) * zs + EOS130) * zs
                    + EOS030
                )
                * zt
                + (((EOS420 * zs + EOS320) * zs + EOS220) * zs + EOS120) * zs
                + EOS020
            )
            * zt
            + ((((EOS510 * zs + EOS410) * zs + EOS310) * zs + EOS210) * zs + EOS110)
            * zs
            + EOS010
        )
        * zt
        + (
            ((((EOS600 * zs + EOS500) * zs + EOS400) * zs + EOS300) * zs + EOS200) * zs
            + EOS100
        )
        * zs
        + EOS000
    )
    zh = depth * 1.0e-4
    rho = ((zn3 * zh + zn2) * zh + zn1) * zh + zn0
    return rho * ztm

def compute_density_tensor(batch, file_mask_LR):
    """
    Compute density from temperature, salinity, and mask tensors.

    Parameters:
        batch (dict): Contains tensors for "soce" (salinity) and "toce" (temperature).
        file_mask_LR: Contains mask tensors.

    Returns:
        torch.Tensor: Computed density.
    """
    bsize = batch["soce"].shape[0]
    device = batch["soce"].device
    dtype = batch["soce"].dtype

    data = file_mask_LR.e3t_0.copy().expand_dims({'batch': bsize})  

    #pass to tensor
    #data = torch.tensor(data.values, device=device, dtype=dtype)
    #soce = data.clone()
    soce = batch["soce"]
    #toce = data.clone()
    toce = batch["toce"]

    #tmask = data.clone()
    tmask = torch.tensor(np.repeat(file_mask_LR.tmask.values[None], bsize, 0), device=device, dtype=dtype)

    # Compute density
    density= get_density_at_surface_tensor(toce, soce, tmask)
    return density

#%%
if __name__ =='__main__' :
    # Compute the mean density profile of the training set used by constraints C1 and C2 (mean_density_train.txt)
    import sys
    from __init__ import PRP
    sys.path.append(f'{PRP}/Diffusion_Model/')
    from configs.base_config import TrainingConfig
    from DataLoader import get_dataloader

    config = TrainingConfig()
    train_dataloader = get_dataloader(config.data_file, transform=None, batch_size=50, shuffle=False)

    file_mask_LR = xr.open_dataset(f"{PRP}/Results/analysis_scripts/data/DINO_1deg_mesh_mask_david_renamed.nc").sel(time_counter=0)
    mask = file_mask_LR.rename({"nav_lev":"depth","y":"nav_lat","x":"nav_lon"})

#%%
    #compute mean density per z level for the training dataset
    density_training = torch.zeros([1,36], device='mps')
    nan_count = torch.zeros([1,36], device='mps')
    BATCH_SIZE = 50
    num_elt = 0
    
    for step, batch in enumerate(train_dataloader):
        density = compute_density_tensor({k : v.to('mps') for k, v in batch.items()}, mask)
        print(density.nanmean(dim=[0, -1,-2])[0])
        density_training = density_training + torch.nansum(density, dim=[0,-1, -2])
        num_elt += BATCH_SIZE
        if step ==0:
            nan_count = torch.isnan(density[0,:,:,:]).sum(dim=(1,2))

    N =  num_elt * 199 * 62 * torch.ones([1,36], device='mps') - nan_count * num_elt

    mean_density_train = density_training / N
    mean_density_train[0, -1]= 0.0 #remove nan

    mean_dens = mean_density_train.cpu().numpy()

    plt.figure(figsize=(6, 8))
    scatter = plt.scatter(np.zeros_like(mask.e3t_0.depth[:-1]), mask.e3t_0.depth[:-1], c=mean_dens[0, :-1], cmap="viridis", label="Mean Density")
    #plt.scatter(mean_dens[0, :-1], , label="Mean Density")
    plt.gca().invert_yaxis()  
    plt.xlabel("Mean Density")
    #plt.ylabel("Depth")
    plt.title("Mean Density vs Depth")
    plt.colorbar(scatter, label="Mean Density")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()


#%%
# Save to text file
    np.savetxt(f'{PRP}/Results/analysis_scripts/mean_density_train.txt', mean_dens, fmt='%.6f')


# %%
