import sys
import os
import numpy as np
import pyodc as odc
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import matplotlib.pyplot as plt
import sys
import xarray as xr  
from datetime import datetime, timedelta
import glob
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import FormatStrFormatter
import matplotlib.cm as cm
from matplotlib.colors import TwoSlopeNorm
import matplotlib.gridspec as gridspec
import string
from matplotlib.ticker import AutoMinorLocator, NullLocator
from string import ascii_lowercase

def load_experiment(folder, tag, datasets=None):
    """
    Load selected datasets from an experiment.

    Parameters
    ----------
    folder : str
        Path to the experiment folder.

    tag : str
        Common tag identifying the experiment files.

    datasets : list of str, optional
        List of datasets to load.

        Available options:
        - "ice_emis"
        - "models"
        - "properties_grid"
        - "properties_obs"
        - "seaice"
        - "tbobs"
        - "tbsim"
        - "tbsim_ini"
        - "tbzero"

        Default: ["tbobs", "tbsim"]
    """

    # By default, only load the datasets most commonly needed
    if datasets is None:
        datasets = ["tbobs", "tbsim"]

    print(f"\nLoading experiment from:\n{folder}\n")
    print(f"Requested datasets: {datasets}\n")

    # Mapping between dictionary names and file prefixes
    file_prefixes = {
        "ice_emis": "ice_emis_",
        "models": "models_",
        "properties_grid": "properties_grid_",
        "properties_obs": "properties_obs_",
        "seaice": "seaice_",
        "tbobs": "tbobs_",
        "tbsim": "tbsim_",
        "tbsim_ini": "tbsim_initial_",
        "tbzero": "tbzero_",
    }

    # Check that requested datasets are valid
    invalid = set(datasets) - set(file_prefixes.keys())

    if invalid:
        raise ValueError(
            f"Unknown dataset(s): {invalid}\n"
            f"Available datasets: {list(file_prefixes.keys())}"
        )

    result = {}

    # Load only the requested datasets
    for name in datasets:

        prefix = file_prefixes[name]

        filename = os.path.join(
            folder,
            f"{prefix}{tag}.nc"
        )

        if not os.path.exists(filename):
            raise FileNotFoundError(
                f"File not found:\n{filename}"
            )

        print(f"Loading: {os.path.basename(filename)}")

        result[name] = xr.open_dataset(filename)

    # Save file names
    result["file_names"] = {
        name: os.path.join(folder, f"{file_prefixes[name]}{tag}.nc")
        for name in datasets
    }

    return result

# Filter one day
def filter_by_day(tbobs, tbsim, scanpos_all, fg_dep_all, date_tb):

    tbobs_f = tbobs.where(
        tbobs["date_time_fromjd"].dt.floor("D") == date_tb,
        drop=True
    )

    tbsim_f = tbsim.where(
        tbsim["date_time_fromjd"].dt.floor("D") == date_tb,
        drop=True
    )

    # Same iobs as the selected tbsim observations
    scanpos_f = scanpos_all.sel(iobs=tbsim_f.iobs)
    fg_dep_f = fg_dep_all.sel(iobs=tbsim_f.iobs)

    return tbobs_f, tbsim_f, scanpos_f, fg_dep_f

#Plot utilities
def polarCentral_set_latlim(lat_lims, ax):
    ax.set_extent([-180, 180, lat_lims[0], lat_lims[1]], ccrs.PlateCarree())
    theta = np.linspace(0, 2*np.pi, 100)
    center, radius = [0.5, 0.5], 0.5 #0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

def sp_map(*nrs, hemisphere="north", **kwargs):

    if hemisphere == "north":
        projection = ccrs.NorthPolarStereo()
    elif hemisphere == "south":
        projection = ccrs.SouthPolarStereo()
    else:
        raise ValueError(
            "hemisphere must be either 'north' or 'south'"
        )

    return plt.subplots(
        *nrs,
        subplot_kw={'projection': projection},
        **kwargs
    )

def plot_tb_compare_experiments(
    tbobs_exp1_f,
    tbsim_exp1_f,
    tbobs_exp2_f,
    tbsim_exp2_f,
    title,
    outfile,
    hemisphere="north"
):

    channel_names = ["23V", "31V", "50V", "53V", "89V"]
    nchannels = len(channel_names)

    # ============================================================
    # Select hemisphere
    # ============================================================

    if hemisphere.lower() == "north":
        projection = ccrs.NorthPolarStereo()
        lat_lims = [50, 90]

    elif hemisphere.lower() == "south":
        projection = ccrs.SouthPolarStereo()
        lat_lims = [-90, -50]

    else:
        raise ValueError(
            "hemisphere must be either 'north' or 'south'"
        )

    # ============================================================
    # Figure: 3 rows × 5 channels
    # Row 1 = Observations
    # Row 2 = Exp1
    # Row 3 = Exp2
    # ============================================================

    fig, axes = plt.subplots(
        3,
        nchannels,
        figsize=(9, 9),
        subplot_kw={"projection": projection}
    )

    fig.subplots_adjust(
        left=0,
        right=1,
        bottom=0,
        top=0.95,
        wspace=0,
        hspace=0.1
    )

    row_labels = [
        "Observed BT\n       [K]",
        "Sim. BT\nExp1 [K]",
        "Sim. BT\nExp2 [K]"
    ]

    # ============================================================
    # Loop over channels
    # ============================================================

    for ch in range(nchannels):

        # --------------------------------------------------------
        # Select data
        # --------------------------------------------------------

        tb_obs_ch = tbobs_exp1_f.isel(channel=ch)

        tb_sim_exp1_ch = tbsim_exp1_f.isel(channel=ch)
        tb_sim_exp2_ch = tbsim_exp2_f.isel(channel=ch)

        # --------------------------------------------------------
        # Common color limits
        # --------------------------------------------------------

        vmin = min(
            tb_obs_ch.tb.min().item(),
            tb_sim_exp1_ch.tb.min().item(),
            tb_sim_exp2_ch.tb.min().item()
        )

        vmax = max(
            tb_obs_ch.tb.max().item(),
            tb_sim_exp1_ch.tb.max().item(),
            tb_sim_exp2_ch.tb.max().item()
        )

        # ========================================================
        # ROW 1 — OBSERVATIONS
        # ========================================================

        ax = axes[0, ch]

        polarCentral_set_latlim(lat_lims, ax)

        im = ax.scatter(
            tb_obs_ch.lon,
            tb_obs_ch.lat,
            c=tb_obs_ch.tb,
            s=2,
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree()
        )

        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            shrink=0.75,
            pad=0.03
        )

        cbar.ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.0f")
        )

        cbar.ax.tick_params(labelsize=12)

        ax.set_title(
            channel_names[ch],
            fontsize=18,
            y=1.05
        )

        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=(0.7, 0.75, 0.8)
        )
        ax.add_feature(
            cfeature.LAND,
            facecolor="gray"
        )
        ax.gridlines()

        # ========================================================
        # ROW 2 — EXP1
        # ========================================================

        ax = axes[1, ch]

        polarCentral_set_latlim(lat_lims, ax)

        im = ax.scatter(
            tb_sim_exp1_ch.lon,
            tb_sim_exp1_ch.lat,
            c=tb_sim_exp1_ch.tb,
            s=2,
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree()
        )

        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            shrink=0.75,
            pad=0.03
        )

        cbar.ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.0f")
        )

        cbar.ax.tick_params(labelsize=12)

        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=(0.7, 0.75, 0.8)
        )
        ax.add_feature(
            cfeature.LAND,
            facecolor="gray"
        )
        ax.gridlines()

        # ========================================================
        # ROW 3 — EXP2
        # ========================================================

        ax = axes[2, ch]

        polarCentral_set_latlim(lat_lims, ax)

        im = ax.scatter(
            tb_sim_exp2_ch.lon,
            tb_sim_exp2_ch.lat,
            c=tb_sim_exp2_ch.tb,
            s=2,
            cmap="jet",
            vmin=vmin,
            vmax=vmax,
            transform=ccrs.PlateCarree()
        )

        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            shrink=0.75,
            pad=0.03
        )

        cbar.ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.0f")
        )

        cbar.ax.tick_params(labelsize=12)

        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=(0.7, 0.75, 0.8)
        )
        ax.add_feature(
            cfeature.LAND,
            facecolor="gray"
        )
        ax.gridlines()

    # ============================================================
    # Row labels
    # ============================================================

    for i, label in enumerate(row_labels):

        axes[i, 0].text(
            -0.45,
            0.5,
            label,
            transform=axes[i, 0].transAxes,
            rotation=90,
            va="center",
            fontsize=18
        )

    # ============================================================
    # Figure title
    # ============================================================

    fig.suptitle(
        title,
        fontsize=22,
        y=1.02
    )

    # ============================================================
    # Panel letters
    # ============================================================

    letters = string.ascii_lowercase
    k = 0

    for i in range(axes.shape[0]):

        for j in range(axes.shape[1]):

            ax = axes[i, j]

            ax.text(
                0.01,
                1,
                f"{letters[k]})",
                transform=ax.transAxes,
                fontsize=14,
                va="top",
                ha="left"
            )

            k += 1

    # ============================================================
    # Save
    # ============================================================

    fig.savefig(
        outfile,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

def plot_tb_diff_compare_experiments(
    tbobs_exp1_f,
    tbsim_exp1_f,
    tbobs_exp2_f,
    tbsim_exp2_f,
    fg_dep_f,
    title,
    outfile,
    hemisphere="north"
):

    channel_names = ["23V", "31V", "50V", "53V", "89V"]
    nchannels = len(channel_names)

    # ============================================================
    # Select hemisphere
    # ============================================================

    if hemisphere.lower() == "north":
        projection = ccrs.NorthPolarStereo()
        lat_lims = [50, 90]

    elif hemisphere.lower() == "south":
        projection = ccrs.SouthPolarStereo()
        lat_lims = [-90, -50]

    else:
        raise ValueError(
            "hemisphere must be either 'north' or 'south'"
        )

    # ============================================================
    # Experiments
    # ============================================================

    tbsim_all = {
        "exp1": tbsim_exp1_f,
        "exp2": tbsim_exp2_f
    }

    exp_names = list(tbsim_all.keys())
    n_exp = len(exp_names)

    # ============================================================
    # Figure
    # ============================================================

    fig, axes = plt.subplots(
        n_exp + 1,
        nchannels,
        figsize=(9, 9),
        subplot_kw={"projection": projection}
    )

    fig.subplots_adjust(
        left=0,
        right=1,
        bottom=0,
        top=0.96,
        wspace=0,
        hspace=0.1
    )

    row_labels = [
        "FG departure\n       [K]"
    ] + [
        f"Obs − Sim\n {e} [K]"
        for e in exp_names
    ]

    # ============================================================
    # Loop over each channel
    # ============================================================

    for ch in range(nchannels):

        # Select channel
        tb_obs_ch = tbobs_exp1_f.isel(channel=ch)
        fg_dep_ch = fg_dep_f.isel(channel=ch)

        # Compute Obs - Sim
        tb_diff_all = [
            tb_obs_ch.tb - tbsim_all[e].isel(channel=ch).tb
            for e in exp_names
        ]

        # Common limits
        vmin = min(
            fg_dep_ch.min().item(),
            min(diff.min().item() for diff in tb_diff_all)
        )

        vmax = max(
            fg_dep_ch.max().item(),
            max(diff.max().item() for diff in tb_diff_all)
        )

        # Colormap centered at zero
        zero_pos_diff = (0 - vmin) / (vmax - vmin)

        cmap_custom_diff = LinearSegmentedColormap.from_list(
            "blue_white_red",
            [
                (0.0, "navy"),
                (zero_pos_diff, "white"),
                (1.0, "darkred")
            ]
        )

        # ========================================================
        # ROW 1 — FG DEPARTURE
        # ========================================================

        ax = axes[0, ch]

        polarCentral_set_latlim(lat_lims, ax)

        im = ax.scatter(
            tb_obs_ch.lon,
            tb_obs_ch.lat,
            c=fg_dep_ch,
            s=2,
            cmap=cmap_custom_diff,
            norm=Normalize(vmin=vmin, vmax=vmax),
            transform=ccrs.PlateCarree()
        )

        cbar = plt.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            shrink=0.75,
            pad=0.03
        )

        cbar.ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.1f")
        )

        cbar.set_ticks([vmin, 0.0, vmax])
        cbar.ax.tick_params(labelsize=15)

        ax.set_title(
            channel_names[ch],
            fontsize=18,
            y=1.05
        )

        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=(0.7, 0.75, 0.8)
        )
        ax.add_feature(
            cfeature.LAND,
            facecolor="gray"
        )
        ax.gridlines()

        # ========================================================
        # ROWS 2–3 — OBS - SIM
        # ========================================================

        for i, exp in enumerate(exp_names):

            ax = axes[i + 1, ch]

            polarCentral_set_latlim(lat_lims, ax)

            im = ax.scatter(
                tb_obs_ch.lon,
                tb_obs_ch.lat,
                c=tb_diff_all[i],
                s=2,
                cmap=cmap_custom_diff,
                norm=Normalize(vmin=vmin, vmax=vmax),
                transform=ccrs.PlateCarree()
            )

            cbar = plt.colorbar(
                im,
                ax=ax,
                orientation="horizontal",
                shrink=0.75,
                pad=0.03
            )

            cbar.ax.xaxis.set_major_formatter(
                FormatStrFormatter("%.1f")
            )

            cbar.set_ticks([vmin, 0.0, vmax])
            cbar.ax.tick_params(labelsize=15)

            ax.add_feature(cfeature.COASTLINE)
            ax.add_feature(
                cfeature.OCEAN,
                facecolor=(0.7, 0.75, 0.8)
            )
            ax.add_feature(
                cfeature.LAND,
                facecolor="gray"
            )
            ax.gridlines()

    # ============================================================
    # Row labels
    # ============================================================

    for i, label in enumerate(row_labels):

        axes[i, 0].text(
            -0.45,
            0.5,
            label,
            transform=axes[i, 0].transAxes,
            rotation=90,
            va="center",
            fontsize=18
        )

    # ============================================================
    # Figure title
    # ============================================================

    fig.suptitle(
        title,
        fontsize=22,
        y=1.03
    )

    # ============================================================
    # Panel letters
    # ============================================================

    letters = string.ascii_lowercase
    k = 0

    for i in range(axes.shape[0]):

        for j in range(axes.shape[1]):

            ax = axes[i, j]

            ax.text(
                0.01,
                1,
                f"{letters[k]})",
                transform=ax.transAxes,
                fontsize=14,
                va="top",
                ha="left"
            )

            k += 1

    # ============================================================
    # Save
    # ============================================================

    fig.savefig(
        outfile,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

folder = "/perm/dnk8355/paper2026/outputs_training"
folder_plot = "/perm/dnk8355/paper2026/outputs_training/plots_wmo/def_plots"

experiments = {
    "exp1": {
        "folder": os.path.join(folder, "exp1_METOPBandC"),
        "tag": "1april2024_31march2026_bg_emis07_with_losses_adjusted_obs_errors_bg_biasice0_ocean0_bg_bias_err1_7neurons_update_false_sic0_002_newimplementation_in_emisNN_with_angle_25epochs_sbatch_python3_10"
    },
    
    "exp2": {
        "folder": os.path.join(folder, "exp2_METOPBandC_save_corrected"),
        "tag": "1april2024_31march2026_bg_emis07_with_losses_adjusted_obs_errors_bg_biasice0_ocean0_bg_bias_err1_7neurons_update_false_sic0_002_newimplementation_in_emisNN_with_angle_and_zenith_25epochs_sbatch_python3_10"
    }
}


exp1 = load_experiment(
    experiments["exp1"]["folder"],
    experiments["exp1"]["tag"], datasets=["ice_emis","seaice","tbobs", "tbsim"]
)

exp2 = load_experiment(
    experiments["exp2"]["folder"],
    experiments["exp2"]["tag"], datasets=["ice_emis","seaice","tbobs", "tbsim"]
)


# ============================================================
# SELECT WHAT TO PLOT
# ============================================================

make_maps = False
make_scanpos = True

if make_maps:
    scanpos_metopB =xr.open_dataset("/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOPB_SCANPOS.nc")
    scanpos_metopC =xr.open_dataset("/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOPC_SCANPOS.nc")

    scanpos_all = xr.DataArray(
        np.concatenate([
            scanpos_metopB["SCANPOS"].values,
            scanpos_metopC["SCANPOS"].values
        ]),
        dims=("iobs",),
        coords={"iobs": exp1["tbsim"]["iobs"]},
        name="SCANPOS"
    )

    
    fg_dep_metopB = xr.open_dataset("/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOP-B_FG_DEP.nc")
    fg_dep_metopC = xr.open_dataset("/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOP-C_FG_DEP.nc")
    # Add the missing channel 15 to Metop-B
    fg_dep_metopB_aligned = fg_dep_metopB["FG_DEP"].reindex(
        channel=[1.0, 2.0, 3.0, 4.0, 15.0]
    )
    
    fg_dep_metopC_aligned = fg_dep_metopC["FG_DEP"].reindex(
        channel=[1.0, 2.0, 3.0, 4.0, 15.0]
    )
    
    del fg_dep_metopB, fg_dep_metopC
    fg_dep_all = xr.concat(
        [
            fg_dep_metopB_aligned,
            fg_dep_metopC_aligned
        ],
        dim="obs"
    )
    
    fg_dep_all = fg_dep_all.rename({"obs": "iobs"})
    
    fg_dep_all = fg_dep_all.assign_coords(
        iobs=exp1["tbsim"]["iobs"]
    )
    
    del fg_dep_metopB_aligned, fg_dep_metopC_aligned

    target_date = np.datetime64("2024-04-01")
    tbobs_exp1_f, tbsim_exp1_f, scanpos_exp1_f, fg_dep_exp1_f = filter_by_day(
        exp1["tbobs"],
        exp1["tbsim"],
        scanpos_all,
        fg_dep_all,
        target_date
    )
    
    tbobs_exp2_f, tbsim_exp2_f, scanpos_exp2_f, fg_dep_exp2_f = filter_by_day(
        exp2["tbobs"],
        exp2["tbsim"],
        scanpos_all,
        fg_dep_all,
        target_date
    )
    
    plot_tb_compare_experiments(
        tbobs_exp1_f,
        tbsim_exp1_f,
        tbobs_exp2_f,
        tbsim_exp2_f,
        title=str(pd.to_datetime(target_date).strftime("%d/%m/%Y")),
        outfile=os.path.join(
            folder_plot,
            f"BT_comparison_NH_{str(target_date)}.png"
        ),
        hemisphere="north"
    )
    
    plot_tb_compare_experiments(
        tbobs_exp1_f,
        tbsim_exp1_f,
        tbobs_exp2_f,
        tbsim_exp2_f,
        title=str(pd.to_datetime(target_date).strftime("%d/%m/%Y")),
        outfile=os.path.join(
            folder_plot,
            f"BT_comparison_SH_{str(target_date)}.png"
        ),
        hemisphere="south"
    )
    
    
    plot_tb_diff_compare_experiments(
        tbobs_exp1_f,
        tbsim_exp1_f,
        tbobs_exp2_f,
        tbsim_exp2_f,
        fg_dep_exp1_f,
        title=str(pd.to_datetime(target_date).strftime("%d/%m/%Y")),
        outfile=os.path.join(
            folder_plot,
            f"BT_diff_NH_{str(target_date)}.png"
        ),
        hemisphere="north"
    )
    
    plot_tb_diff_compare_experiments(
        tbobs_exp1_f,
        tbsim_exp1_f,
        tbobs_exp2_f,
        tbsim_exp2_f,
        fg_dep_exp1_f,
        title=str(pd.to_datetime(target_date).strftime("%d/%m/%Y")),
        outfile=os.path.join(
            folder_plot,
            f"BT_diff_NH_{str(target_date)}.png"
        ),
        hemisphere="south"
    )


# ============================================================
# SELECT WHAT TO USE AS X-AXIS
# ============================================================
coordinate_type = "zenith"   # "scanpos" or "zenith"

if make_scanpos:
    # ========================================================
    # LOAD SCANPOS
    # ========================================================

    scanpos_metopB = xr.open_dataset(
        "/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOP-B_SCANPOS.nc"
    )

    scanpos_metopC = xr.open_dataset(
        "/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOP-C_SCANPOS.nc"
    )

    # ========================================================
    # LOAD ZENITH
    # ========================================================

    zenith_metopB = xr.open_dataset(
        "/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOP-B_ZENITH.nc"
    )

    zenith_metopC = xr.open_dataset(
        "/perm/dnk8355/paper2026/netcdf_1april2024_31march2026/METOP-C_ZENITH.nc"
    )

    # ========================================================
    # CONCATENATE METOP-B + METOP-C
    # ========================================================

    scanpos_all = xr.DataArray(
        np.concatenate([
            scanpos_metopB["SCANPOS"].values,
            scanpos_metopC["SCANPOS"].values
        ]),
        dims=("iobs",),
        coords={
            "iobs": exp1["tbobs"]["iobs"]
        },
        name="scanpos"
    )

    zenith_all = xr.DataArray(
        np.concatenate([
            zenith_metopB["ZENITH"].values,
            zenith_metopC["ZENITH"].values
        ]),
        dims=("iobs",),
        coords={
            "iobs": exp1["tbobs"]["iobs"]
        },
        name="zenith"
    )

    # ========================================================
    # CHECK
    # ========================================================

    print("Number of observations:")
    print("TBobs:", exp1["tbobs"].sizes["iobs"])
    print("SCANPOS:", scanpos_all.sizes["iobs"])
    print("ZENITH:", zenith_all.sizes["iobs"])


    # ========================================================
    # CALCULATE MEAN ZENITH FOR EACH SCANPOS
    #
    # This gives the natural zenith angle associated with
    # each scan position.
    # ========================================================

    mean_zenith_scanpos = (
        xr.Dataset({
            "zenith": zenith_all,
            "scanpos": scanpos_all
        })
        .groupby("scanpos")
        .mean()
    )
    unique_scanpos = np.sort(
        mean_zenith_scanpos["scanpos"].values
    )
    n_scanpos = len(unique_scanpos)
    n_zenith_levels = n_scanpos // 2
    
    print("\nMean zenith for each scan position:")
    print(
        mean_zenith_scanpos["zenith"].values
    )


    # ========================================================
    # DEFINE THE 15 SYMMETRIC ZENITH LEVELS
    #
    # SCANPOS 1  + 30
    # SCANPOS 2  + 29
    # ...
    # SCANPOS 15 + 16
    #
    # Each pair corresponds to one zenith angle.
    # ========================================================

    zenith_values_all = (
        mean_zenith_scanpos["zenith"].values
    )

    zenith_levels = np.array([
        np.mean([
            zenith_values_all[i],
            zenith_values_all[-(i + 1)]
        ])
        for i in range(
            len(zenith_values_all) // 2
        )
    ])

    print("\nZenith levels used for the analysis:")
    print(zenith_levels)
    
    # ========================================================
    # CREATE SCANPOS -> ZENITH MAPPING
    #
    # Example:
    #
    # SCANPOS 1  -> 57.67
    # SCANPOS 30 -> 57.67
    #
    # SCANPOS 2  -> 53.11
    # SCANPOS 29 -> 53.11
    # ========================================================
    
    scanpos_to_zenith = {}
    
    for i in range(n_zenith_levels):
    
        scanpos_to_zenith[unique_scanpos[i]] = zenith_levels[i]
    
        scanpos_to_zenith[
            unique_scanpos[-(i + 1)]
        ] = zenith_levels[i]
    
    # ========================================================
    # FUNCTION: DEPARTURE VS SCANPOS OR ZENITH
    # ========================================================
    
    def calculate_mean_quantity_vs_coordinate(
        exp,
        quantity="departure",
        coordinate_type="scanpos",
        lat_min=None,
        lat_max=None,
        season=None,
        hemisphere=None,
        sic_threshold=None
    ):
        #quantity can be "departure" or "ice_emis"
        #coordinate_type can be "scanpos" or "zenith"
        # ----------------------------------------------------
        # Select observations and quantity to analyse
        # ----------------------------------------------------

        tbobs = exp["tbobs"]

        if quantity.lower() == "departure":

            if "tbsim" not in exp:
                raise ValueError(
                    "The 'tbsim' dataset is required for departure."
                )

            tbsim = exp["tbsim"]

            values = tbobs["tb"] - tbsim["tb"]

        elif quantity.lower() == "ice_emis":

            if "ice_emis" not in exp:
                raise ValueError(
                    "The 'ice_emis' dataset is required."
                )

            values = exp["ice_emis"]["ice_emis"]

        else:

            raise ValueError(
                "quantity must be 'departure' or 'ice_emis'"
            )

        
        # ----------------------------------------------------
        # Optional sea ice concentration filtering
        # Apply BEFORE calculating departure
        # ----------------------------------------------------

        if sic_threshold is not None:

            sic = exp["seaice"]["seaice"]

            # NumPy array: dimensions (grid, lagstep)
            sic_array = sic.values

            # Observation indices
            igrid = tbobs["igrid"].values
            istep = tbobs["istep"].values

            # Direct indexing: lagstep starts at -1
            sic_obs = sic_array[igrid, istep + 1]
            # Keep observations with SIC > threshold
            mask = sic_obs > sic_threshold

            # Filter by position rather than looking up iobs labels
            tbobs = tbobs.isel(iobs=mask)
            values = values.isel(iobs=mask)

        # ----------------------------------------------------
        # Latitude filtering
        # ----------------------------------------------------
    
        if lat_min is not None:

            values = values.where(
                tbobs["lat"] >= lat_min,
                drop=True
            )

        if lat_max is not None:

            values = values.where(
                tbobs["lat"] <= lat_max,
                drop=True
            )

        # Keep metadata aligned with the remaining observations
        tbobs = tbobs.sel(iobs=values["iobs"])

        # ----------------------------------------------------
        # Seasonal filtering
        # ----------------------------------------------------
    
        if season is not None:
    
            dates = tbobs["date_time_fromjd"]
            months = dates.dt.month
    
    
            if hemisphere == "north":
    
                if season == "summer":
    
                    selected_months = [6, 7, 8]
    
                elif season == "winter":
    
                    selected_months = [12, 1, 2]
    
                else:
    
                    raise ValueError(
                        "season must be 'summer' or 'winter'"
                    )
    
    
            elif hemisphere == "south":
    
                if season == "summer":
    
                    selected_months = [12, 1, 2]
    
                elif season == "winter":
    
                    selected_months = [6, 7, 8]
    
                else:
    
                    raise ValueError(
                        "season must be 'summer' or 'winter'"
                    )
    
    
            else:
    
                raise ValueError(
                    "hemisphere must be 'north' or 'south' "
                    "when season is specified"
                )
    
    
            values = values.where(
                months.isin(selected_months),
                drop=True
            )
    
    
        # ----------------------------------------------------
        # Select SCANPOS corresponding to remaining observations
        # ----------------------------------------------------
    
        scanpos_filtered = scanpos_all.sel(
            iobs=values["iobs"]
        )
    
    
        # ====================================================
        # CASE 1: SCANPOS
        # ====================================================
    
        if coordinate_type.lower() == "scanpos":
    
            values = values.assign_coords(
                scanpos=scanpos_filtered
            )

            grouped = values.groupby("scanpos")

            result = xr.Dataset({
                "mean_val": grouped.mean(dim="iobs"),
                "n_valid": grouped.count(dim="iobs")
            })

            return result
    
    
        # ====================================================
        # CASE 2: ZENITH
        #
        # Combine symmetric scan positions
        # ====================================================
    
        elif coordinate_type.lower() == "zenith":
    
            # Convert every SCANPOS to its corresponding
            # symmetric zenith level
    
            zenith_values = np.array([
                scanpos_to_zenith[sp]
                for sp in scanpos_filtered.values
            ])
    
    
            zenith_coordinate = xr.DataArray(
                zenith_values,
                dims=["iobs"],
                coords={
                    "iobs": values["iobs"]
                },
                name="zenith"
            )
    
    
            values = values.assign_coords(
                zenith=zenith_coordinate
            )

            grouped = values.groupby("zenith")

            result = xr.Dataset({
                "mean_val": grouped.mean(dim="iobs"),
                "n_valid": grouped.count(dim="iobs")
            })
            return result
    
    
        # ====================================================
        # ERROR
        # ====================================================
    
        else:
    
            raise ValueError(
                "coordinate_type must be 'scanpos' or 'zenith'"
            )

    # ========================================================
    # CHANNEL NAMES
    # ========================================================
    
    channel_names = [
        "23V",
        "31V",
        "50V",
        "53V",
        "89V"
    ]
    
    
    # ========================================================
    # COLOR-BLIND FRIENDLY PALETTE
    # Okabe-Ito
    # ========================================================
    
    channel_colors = [
        "#0072B2",   # Blue
        "#E69F00",   # Orange
        "#009E73",   # Green
        "#CC79A7",   # Purple
        "#D55E00"    # Vermillion
    ]
    
    
    # ========================================================
    # FIGURE 1
    #
    # Exp1
    # All latitudes
    # All time
    #
    # Mean(TBobs - TBsim) vs SCANPOS/ZENITH
    # All channels in one plot
    # ========================================================
    experiment_number = 1
    sic_threshold = None

    mean_departure_exp1 = calculate_mean_quantity_vs_coordinate(
        exp=exp1,
        quantity="departure",
        coordinate_type=coordinate_type, sic_threshold=sic_threshold
    )
    
    
    # ========================================================
    # SORT BY X COORDINATE
    #
    # Particularly useful for zenith, so that the curve goes
    # from the smallest to the largest zenith angle.
    # ========================================================
    
    if coordinate_type.lower() == "scanpos":
    
        mean_departure_exp1 = mean_departure_exp1.sortby(
            "scanpos"
        )
    
    elif coordinate_type.lower() == "zenith":
    
        mean_departure_exp1 = mean_departure_exp1.sortby(
            "zenith"
        )
    
    else:
    
        raise ValueError(
            "coordinate_type must be 'scanpos' or 'zenith'"
        )
    
    
    # --------------------------------------------------------
    # Create figure
    # --------------------------------------------------------
    
    fig, ax = plt.subplots(
        figsize=(12, 7)
    )
    
    
    # --------------------------------------------------------
    # X-axis
    # --------------------------------------------------------
    
    if coordinate_type.lower() == "scanpos":
    
        x = mean_departure_exp1["scanpos"]
    
        xlabel = "Scan position"
    
    
    elif coordinate_type.lower() == "zenith":
    
        x = mean_departure_exp1["zenith"]
    
        xlabel = "Zenith angle [°]"
    
    
    # --------------------------------------------------------
    # Plot each channel
    # --------------------------------------------------------
    
    for ich in range(
        mean_departure_exp1.sizes["channel"]
    ):
    
        ax.plot(
            x,
            mean_departure_exp1.isel(channel=ich),
            marker="o",
            markersize=5,
            linewidth=2,
            color=channel_colors[ich],
            label=f"Channel {channel_names[ich]}"
        )
    
    
    # --------------------------------------------------------
    # Zero line
    # --------------------------------------------------------
    
    ax.axhline(
        0,
        color="black",
        linewidth=1
    )
    
    
    # --------------------------------------------------------
    # Axis labels
    # --------------------------------------------------------
    
    ax.set_xlabel(
        xlabel,
        fontsize=18
    )
    
    ax.set_ylabel(
        "Mean (TBobs − TBsim) [K]",
        fontsize=18
    )
    
    
    # --------------------------------------------------------
    # Tick labels
    # --------------------------------------------------------
    
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=16
    )
    
    
    # --------------------------------------------------------
    # Zenith axis
    #
    # Fixed range 0-60 degrees
    # --------------------------------------------------------
    
    if coordinate_type.lower() == "zenith":
    
        ax.set_xlim(
            0,
            60
        )
        ax.set_ylim(
            -1.1,
            2
        )        
    
        ax.set_xticks(
            np.arange(
                0,
                61,
                10
            )
        )
    else:
        ax.set_ylim(-1.4,2.1) 
    
    
    # --------------------------------------------------------
    # Legend
    #
    # 5 columns
    # Centred
    # Inside the plot
    # --------------------------------------------------------
    
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=5,
        fontsize=13,
        frameon=False
    )
    ax.set_title(
    f"EXP {experiment_number} — SIC > {sic_threshold}",
    fontsize=20,
    pad=15)
    
    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------
    
    fig.tight_layout()
    
    
    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------
    
    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig1_TBobs_minus_TBsim_vs_{coordinate_type}_exp1_SIC_above{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    
    
    plt.show()
    
    plt.close(fig)        


    # ============================================================
    # FIGURE 2
    #
    # All latitudes
    # All time
    #
    # One subplot per channel
    #
    # Exp1 vs Exp2
    #
    # Can be plotted versus:
    #     - scan position
    #     - zenith angle
    # ============================================================
    
    
    # ------------------------------------------------------------
    # Calculate mean departures
    # ------------------------------------------------------------
    
    coordinate_type = "zenith" #"scanpos" #"zenith"
    sic_threshold = 0.5
    quantity="ice_emis" #"departure"

    mean_exp1 = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity=quantity,
        coordinate_type=coordinate_type, sic_threshold=sic_threshold
    )
    
    mean_exp2 = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity=quantity,
        coordinate_type=coordinate_type, sic_threshold=sic_threshold
    )
    
    
    # ------------------------------------------------------------
    # Define x coordinate and sort data
    # ------------------------------------------------------------
    
    if coordinate_type.lower() == "scanpos":
    
        coordinate_name = "scanpos"
    
        xlabel = "Scan position"
    
        mean_exp1 = mean_exp1.sortby(
            coordinate_name
        )
    
        mean_exp2 = mean_exp2.sortby(
            coordinate_name
        )
    
    
    elif coordinate_type.lower() == "zenith":
    
        coordinate_name = "zenith"
    
        xlabel = "Zenith angle [°]"
    
        mean_exp1 = mean_exp1.sortby(
            coordinate_name
        )
    
        mean_exp2 = mean_exp2.sortby(
            coordinate_name
        )
    
    
    else:
    
        raise ValueError(
            "coordinate_type must be 'scanpos' or 'zenith'"
        )
    
    
    # ------------------------------------------------------------
    # Number of channels
    # ------------------------------------------------------------
    
    nchannels = mean_exp1.sizes["channel"]
    
    
    # ------------------------------------------------------------
    # Create figure
    #
    # sharex=False so that x-axis tick labels appear
    # in every subplot
    # ------------------------------------------------------------
    
    fig, axes = plt.subplots(
        nchannels,
        1,
        figsize=(14, 4.5 * nchannels),
        sharex=False
    )
    
    axes = np.atleast_1d(axes)
    
    
    # ------------------------------------------------------------
    # Plot each channel
    # ------------------------------------------------------------
    
    for ich, ax in enumerate(axes):

        # Secondary y-axis for observation counts
        ax_count = ax.twinx()

        # --------------------------------------------------------
        # Background histogram
        # --------------------------------------------------------

        if len(mean_exp1[coordinate_name]) > 1:
            dx = np.median(np.diff(np.sort(mean_exp1[coordinate_name])))
        else:
            dx = 1

        bar_width = dx * 0.4

        ax_count.bar(
            mean_exp1[coordinate_name] - bar_width / 2,
            mean_exp1["n_valid"].isel(channel=ich),
            width=bar_width,
            color="tab:blue",
            alpha=0.18,
            label="Exp1: number of observations",
            zorder=0
        )

        ax_count.bar(
            mean_exp2[coordinate_name] + bar_width / 2,
            mean_exp2["n_valid"].isel(channel=ich),
            width=bar_width,
            color="tab:orange",
            alpha=0.18,
            label="Exp2: number of observations",
            zorder=0
        )

        # --------------------------------------------------------
        # Exp1
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1[coordinate_name],
            mean_exp1['mean_val'].isel(channel=ich),
            color="tab:blue",
            marker="o",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp1: without zenith"
        )
    
    
        # --------------------------------------------------------
        # Exp2
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2[coordinate_name],
            mean_exp2['mean_val'].isel(channel=ich),
            color="tab:orange",
            marker="s",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp2: with zenith"
        )
    
    
        # --------------------------------------------------------
        # Y-axis label
        # --------------------------------------------------------
    
        # --------------------------------------------------------
        # Channel title
        # --------------------------------------------------------
    
        ax.set_title(
            f"Channel {channel_names[ich]}",
            fontsize=24,
            pad=10
        )
    
    
        # --------------------------------------------------------
        # Tick labels
        # --------------------------------------------------------
    
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=20
        )
        if quantity.lower() == "departure":
            ylabel = "Mean (TBobs − TBsim) [K]"
            # --------------------------------------------------------
            # Zero line
            # --------------------------------------------------------
        
            ax.axhline(
                0,
                color="black",
                linewidth=1
            )
        elif quantity.lower() == "ice_emis":
            ylabel = "Sea ice emissivity"  
            ax.set_ylim(
                0.75,
                0.98
            )              
    
        # --------------------------------------------------------
        # Zenith-specific axis formatting
        # --------------------------------------------------------
    
        if coordinate_type.lower() == "zenith":
    
            ax.set_xlim(
                0,
                60
            )
    
            ax.set_xticks(
                np.arange(
                    0,
                    61,
                    10
                )
            )
    
    
        # --------------------------------------------------------
        # Legend
        # --------------------------------------------------------
    
        ax.legend(
            fontsize=20,
            frameon=False
        )
    # ------------------------------------------------------------
    # X-axis label ONLY in the last subplot
    # ------------------------------------------------------------
    
    axes[-1].set_xlabel(
        xlabel,
        fontsize=30
    )


    fig.supylabel(
        ylabel,
        fontsize=30
    )        
    
    # ------------------------------------------------------------
    # Figure title
    # ------------------------------------------------------------
    
    fig.suptitle(
        f"Exp1 vs Exp2 against {xlabel} — All latitudes, SIC > {sic_threshold} ",
        fontsize=30,
        y=0.995
    )
    
    
    # ------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------
    
    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )
    
    
    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------
    
    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig2_comparison_{quantity}_exp1_exp2_by_channel_{coordinate_type}_SIC_above_{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    
    
    plt.show()
    
    plt.close(fig)



    ####EXTRA FIGURE####

    channel_names = ["23V", "31V", "50V", "53V", "89V"]
    zenith_min = min(
        mean_exp1["zenith"].min().item(),
        mean_exp2["zenith"].min().item()
    )

    print(f"Smallest zenith angle: {zenith_min:.2f}°")

    # ------------------------------------------------------------
    # Select mean emissivity at the smallest zenith angle
    # ------------------------------------------------------------

    emis_exp1 = mean_exp1["mean_val"].sel(zenith=zenith_min)
    emis_exp2 = mean_exp2["mean_val"].sel(zenith=zenith_min)

    # ------------------------------------------------------------
    # X-axis: channel names
    # ------------------------------------------------------------

    channels = channel_names

    x = np.arange(len(channels))

    # ------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(
        x,
        emis_exp1.values,
        color="tab:blue",
        marker="o",
        markersize=12,
        linewidth=3,
        label="Exp1: without zenith"
    )

    ax.plot(
        x,
        emis_exp2.values,
        color="tab:orange",
        marker="s",
        markersize=12,
        linewidth=3,
        linestyle="--",
        label="Exp2: with zenith"
    )

    # ------------------------------------------------------------
    # Axis formatting
    # ------------------------------------------------------------

    ax.set_xticks(x)
    ax.set_xticklabels(channels)

    ax.set_xlabel("Channel", fontsize=24)
    ax.set_ylabel("Mean sea ice emissivity", fontsize=24)

    ax.tick_params(axis="both", which="major", labelsize=18)

    ax.set_ylim(0.75, 0.98)

    ax.legend(fontsize=18, frameon=False)

    ax.set_title(
        f"Mean sea ice emissivity at zenith angle {zenith_min:.2f}° "
        f"(SIC > {sic_threshold})",
        fontsize=22
    )

    fig.tight_layout()   

    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------

    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig3_mean_ice_emis_vs_channel_nadir_SIC_above_{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)



























    # ============================================================
    # FIGURE 3
    #
    # Northern Hemisphere
    # Latitude > 44°N
    # All time
    #
    # One subplot per channel
    #
    # Exp1 vs Exp2
    #
    # Can be plotted versus:
    #     - scan position
    #     - zenith angle
    # ============================================================
    
    
    # ------------------------------------------------------------
    # Calculate mean departures
    # ------------------------------------------------------------
    coordinate_type = "scanpos" #"scanpos" #"zenith"
    sic_threshold = 0.5

    mean_exp1_north = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity="departure",
        coordinate_type=coordinate_type,
        lat_min=44,sic_threshold=sic_threshold
    )
    
    mean_exp2_north = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity="departure",
        coordinate_type=coordinate_type,
        lat_min=44,sic_threshold=sic_threshold
    )
    
    
    # ------------------------------------------------------------
    # Define x coordinate and sort data
    # ------------------------------------------------------------
    
    if coordinate_type.lower() == "scanpos":
    
        coordinate_name = "scanpos"
    
        xlabel = "Scan position"
    
        mean_exp1_north = mean_exp1_north.sortby(
            coordinate_name
        )
    
        mean_exp2_north = mean_exp2_north.sortby(
            coordinate_name
        )
    
    
    elif coordinate_type.lower() == "zenith":
    
        coordinate_name = "zenith"
    
        xlabel = "Zenith angle [°]"
    
        mean_exp1_north = mean_exp1_north.sortby(
            coordinate_name
        )
    
        mean_exp2_north = mean_exp2_north.sortby(
            coordinate_name
        )
    
    
    else:
    
        raise ValueError(
            "coordinate_type must be 'scanpos' or 'zenith'"
        )
    
    
    # ------------------------------------------------------------
    # Number of channels
    # ------------------------------------------------------------
    
    nchannels = mean_exp1_north.sizes["channel"]
    
    
    # ------------------------------------------------------------
    # Create figure
    #
    # sharex=False so that x-axis tick labels appear
    # in every subplot
    # ------------------------------------------------------------
    
    fig, axes = plt.subplots(
        nchannels,
        1,
        figsize=(14, 4.5 * nchannels),
        sharex=False
    )
    
    axes = np.atleast_1d(axes)
    
    
    # ------------------------------------------------------------
    # Plot each channel
    # ------------------------------------------------------------
    
    for ich, ax in enumerate(axes):
    
        # --------------------------------------------------------
        # Exp1
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1_north[coordinate_name],
            mean_exp1_north.isel(channel=ich),
            marker="o",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp1: without zenith"
        )
    
    
        # --------------------------------------------------------
        # Exp2
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2_north[coordinate_name],
            mean_exp2_north.isel(channel=ich),
            marker="s",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp2: with zenith"
        )
    
    
        # --------------------------------------------------------
        # Zero line
        # --------------------------------------------------------
    
        ax.axhline(
            0,
            color="black",
            linewidth=1
        )
    
    
        # --------------------------------------------------------
        # Channel title
        # --------------------------------------------------------
    
        ax.set_title(
            f"Channel {channel_names[ich]}",
            fontsize=24,
            pad=10
        )
    
    
        # --------------------------------------------------------
        # Tick labels
        # --------------------------------------------------------
    
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=20
        )
    
    
        # --------------------------------------------------------
        # Zenith-specific axis formatting
        # --------------------------------------------------------
    
        if coordinate_type.lower() == "zenith":
    
            ax.set_xlim(
                0,
                60
            )
    
            ax.set_xticks(
                np.arange(
                    0,
                    61,
                    10
                )
            )
    
    
        # --------------------------------------------------------
        # Legend
        # --------------------------------------------------------
    
        ax.legend(
            fontsize=20,
            frameon=False
        )
    
    
    # ------------------------------------------------------------
    # Common Y-axis label for all subplots
    # ------------------------------------------------------------
    
    fig.supylabel(
        "Mean (TBobs − TBsim) [K]",
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # X-axis label ONLY in the last subplot
    # ------------------------------------------------------------
    
    axes[-1].set_xlabel(
        xlabel,
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # Figure title
    # ------------------------------------------------------------
    
    fig.suptitle(
        f"Exp1 vs Exp2 against {xlabel} — Latitude > 44°N, SIC >{sic_threshold}",
        fontsize=35,
        y=0.995
    )
    
    
    # ------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------
    
    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )
    
    
    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------
    
    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig3_comparison_exp1_exp2_by_channel_{coordinate_type}_NH44_SIC_above_{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    
    
    plt.show()
    
    plt.close(fig)


    # ============================================================
    # FIGURE 4
    #
    # Southern Hemisphere
    # Latitude < -44°S
    # All time
    #
    # One subplot per channel
    #
    # Exp1 vs Exp2
    #
    # Can be plotted versus:
    #     - scan position
    #     - zenith angle
    # ============================================================
    
    
    # ------------------------------------------------------------
    # Calculate mean departures
    # ------------------------------------------------------------
    coordinate_type = "scanpos" #"scanpos" #"zenith"
    sic_threshold = 0.5

    mean_exp1_south = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity="departure",
        coordinate_type=coordinate_type,
        lat_max=-44, sic_threshold=sic_threshold
    )
    
    mean_exp2_south = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity="departure",
        coordinate_type=coordinate_type,
        lat_max=-44, sic_threshold=sic_threshold
    )
    
    
    # ------------------------------------------------------------
    # Define x coordinate and sort data
    # ------------------------------------------------------------
    
    if coordinate_type.lower() == "scanpos":
    
        coordinate_name = "scanpos"
    
        xlabel = "Scan position"
    
        mean_exp1_south = mean_exp1_south.sortby(
            coordinate_name
        )
    
        mean_exp2_south = mean_exp2_south.sortby(
            coordinate_name
        )
    
    
    elif coordinate_type.lower() == "zenith":
    
        coordinate_name = "zenith"
    
        xlabel = "Zenith angle [°]"
    
        mean_exp1_south = mean_exp1_south.sortby(
            coordinate_name
        )
    
        mean_exp2_south = mean_exp2_south.sortby(
            coordinate_name
        )
    
    
    else:
    
        raise ValueError(
            "coordinate_type must be 'scanpos' or 'zenith'"
        )
    
    
    # ------------------------------------------------------------
    # Number of channels
    # ------------------------------------------------------------
    
    nchannels = mean_exp1_south.sizes["channel"]
    
    
    # ------------------------------------------------------------
    # Create figure
    #
    # sharex=False so that x-axis tick labels appear
    # in every subplot
    # ------------------------------------------------------------
    
    fig, axes = plt.subplots(
        nchannels,
        1,
        figsize=(14, 4.5 * nchannels),
        sharex=False
    )
    
    axes = np.atleast_1d(axes)
    
    
    # ------------------------------------------------------------
    # Plot each channel
    # ------------------------------------------------------------
    
    for ich, ax in enumerate(axes):
    
        # --------------------------------------------------------
        # Exp1
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1_south[coordinate_name],
            mean_exp1_south.isel(channel=ich),
            marker="o",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp1: without zenith"
        )
    
    
        # --------------------------------------------------------
        # Exp2
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2_south[coordinate_name],
            mean_exp2_south.isel(channel=ich),
            marker="s",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp2: with zenith"
        )
    
    
        # --------------------------------------------------------
        # Zero line
        # --------------------------------------------------------
    
        ax.axhline(
            0,
            color="black",
            linewidth=1
        )
    
    
        # --------------------------------------------------------
        # Channel title
        # --------------------------------------------------------
    
        ax.set_title(
            f"Channel {channel_names[ich]}",
            fontsize=24,
            pad=10
        )
    
    
        # --------------------------------------------------------
        # Tick labels
        # --------------------------------------------------------
    
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=20
        )
    
    
        # --------------------------------------------------------
        # Zenith-specific axis formatting
        # --------------------------------------------------------
    
        if coordinate_type.lower() == "zenith":
    
            ax.set_xlim(
                0,
                60
            )
    
            ax.set_xticks(
                np.arange(
                    0,
                    61,
                    10
                )
            )
    
    
        # --------------------------------------------------------
        # Legend
        # --------------------------------------------------------
    
        ax.legend(
            fontsize=20,
            frameon=False
        )
    
    
    # ------------------------------------------------------------
    # Common Y-axis label for all subplots
    # ------------------------------------------------------------
    
    fig.supylabel(
        "Mean (TBobs − TBsim) [K]",
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # X-axis label ONLY in the last subplot
    # ------------------------------------------------------------
    
    axes[-1].set_xlabel(
        xlabel,
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # Figure title
    # ------------------------------------------------------------
    
    fig.suptitle(
        f"Exp1 vs Exp2 against {xlabel} — Latitude < 44°S, SIC >{sic_threshold}",
        fontsize=30,
        y=0.995
    )
    
    
    # ------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------
    
    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )
    
    
    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------
    
    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig4_comparison_exp1_exp2_by_channel_{coordinate_type}_SH44_SIC_above_{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    
    
    plt.show()
    
    plt.close(fig)

    
    
    # ============================================================
    # FIGURE 5
    #
    # Northern Hemisphere
    # Latitude > 44°N
    #
    # Exp1 Summer
    # Exp1 Winter
    # Exp2 Summer
    # Exp2 Winter
    #
    # NH:
    # Summer = JJA
    # Winter = DJF
    #
    # Can be plotted versus:
    #     - scan position
    #     - zenith angle
    # ============================================================
    
    
    # ------------------------------------------------------------
    # Calculate mean departures
    # ------------------------------------------------------------
    coordinate_type = "scanpos" #"scanpos" #"zenith"
    sic_threshold = 0.5

    mean_exp1_summer_north = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity="departure",
        coordinate_type=coordinate_type,
        lat_min=44,
        season="summer",
        hemisphere="north",sic_threshold=sic_threshold
    )
    
    mean_exp1_winter_north = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity="departure",
        coordinate_type=coordinate_type,
        lat_min=44,
        season="winter",
        hemisphere="north",sic_threshold=sic_threshold
    )
    
    mean_exp2_summer_north = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity="departure",
        coordinate_type=coordinate_type,
        lat_min=44,
        season="summer",
        hemisphere="north",sic_threshold=sic_threshold
    )
    
    mean_exp2_winter_north = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity="departure",
        coordinate_type=coordinate_type,
        lat_min=44,
        season="winter",
        hemisphere="north",sic_threshold=sic_threshold
    )
    
    
    # ------------------------------------------------------------
    # Define x coordinate and sort data
    # ------------------------------------------------------------
    
    if coordinate_type.lower() == "scanpos":
    
        coordinate_name = "scanpos"
    
        xlabel = "Scan position"
    
        mean_exp1_summer_north = (
            mean_exp1_summer_north.sortby(coordinate_name)
        )
    
        mean_exp1_winter_north = (
            mean_exp1_winter_north.sortby(coordinate_name)
        )
    
        mean_exp2_summer_north = (
            mean_exp2_summer_north.sortby(coordinate_name)
        )
    
        mean_exp2_winter_north = (
            mean_exp2_winter_north.sortby(coordinate_name)
        )
    
    
    elif coordinate_type.lower() == "zenith":
    
        coordinate_name = "zenith"
    
        xlabel = "Zenith angle [°]"
    
        mean_exp1_summer_north = (
            mean_exp1_summer_north.sortby(coordinate_name)
        )
    
        mean_exp1_winter_north = (
            mean_exp1_winter_north.sortby(coordinate_name)
        )
    
        mean_exp2_summer_north = (
            mean_exp2_summer_north.sortby(coordinate_name)
        )
    
        mean_exp2_winter_north = (
            mean_exp2_winter_north.sortby(coordinate_name)
        )
    
    
    else:
    
        raise ValueError(
            "coordinate_type must be 'scanpos' or 'zenith'"
        )
    
    
    # ------------------------------------------------------------
    # Number of channels
    # ------------------------------------------------------------
    
    nchannels = mean_exp1_summer_north.sizes["channel"]
    
    
    # ------------------------------------------------------------
    # Create figure
    #
    # sharex=False so that x-axis tick labels appear
    # in every subplot
    # ------------------------------------------------------------
    
    fig, axes = plt.subplots(
        nchannels,
        1,
        figsize=(14, 4.5 * nchannels),
        sharex=False
    )
    
    axes = np.atleast_1d(axes)
    
    
    # ------------------------------------------------------------
    # Plot each channel
    # ------------------------------------------------------------
    
    for ich, ax in enumerate(axes):
    
        # --------------------------------------------------------
        # Exp1 Summer
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1_summer_north[coordinate_name],
            mean_exp1_summer_north.isel(channel=ich),
            color="darkorange",
            marker="o",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp1: Summer"
        )
    
    
        # --------------------------------------------------------
        # Exp1 Winter
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1_winter_north[coordinate_name],
            mean_exp1_winter_north.isel(channel=ich),
            color="royalblue",
            marker="o",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp1: Winter"
        )
    
    
        # --------------------------------------------------------
        # Exp2 Summer
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2_summer_north[coordinate_name],
            mean_exp2_summer_north.isel(channel=ich),
            color="crimson",
            marker="s",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp2: Summer"
        )
    
    
        # --------------------------------------------------------
        # Exp2 Winter
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2_winter_north[coordinate_name],
            mean_exp2_winter_north.isel(channel=ich),
            color="teal",
            marker="s",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp2: Winter"
        )
    
    
        # --------------------------------------------------------
        # Zero line
        # --------------------------------------------------------
    
        ax.axhline(
            0,
            color="black",
            linewidth=1
        )
    
    
        # --------------------------------------------------------
        # Channel title
        # --------------------------------------------------------
    
        ax.set_title(
            f"Channel {channel_names[ich]}",
            fontsize=24,
            pad=10
        )
    
    
        # --------------------------------------------------------
        # Tick labels
        # --------------------------------------------------------
    
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=20
        )
    
    
        # --------------------------------------------------------
        # Zenith-specific axis formatting
        # --------------------------------------------------------
    
        if coordinate_type.lower() == "zenith":
    
            ax.set_xlim(
                0,
                60
            )
    
            ax.set_xticks(
                np.arange(
                    0,
                    61,
                    10
                )
            )
    
    
        # --------------------------------------------------------
        # Legend
        # --------------------------------------------------------
    
        ax.legend(
            fontsize=20,
            frameon=False,ncol=2
        )
    
    
    # ------------------------------------------------------------
    # X-axis label ONLY in the last subplot
    # ------------------------------------------------------------
    
    axes[-1].set_xlabel(
        xlabel,
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # Common Y-axis label
    # ------------------------------------------------------------
    
    fig.supylabel(
        "Mean (TBobs − TBsim) [K]",
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # Figure title
    # ------------------------------------------------------------
    
    fig.suptitle(
        f"Exp1 vs Exp2 — Summer/Winter — Latitude > 44°N — {xlabel}, SIC >{sic_threshold}",
        fontsize=30,
        y=0.995
    )
    
    
    # ------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------
    
    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )
    
    
    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------
    
    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig5_comparison_exp1_exp2_seasonal_by_channel_{coordinate_type}_NH44_SIC_above_{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    
    
    plt.show()
    
    plt.close(fig)


    # ============================================================
    # FIGURE 6
    #
    # Southern Hemisphere
    # Latitude < -44°S
    #
    # Exp1 Summer
    # Exp1 Winter
    # Exp2 Summer
    # Exp2 Winter
    #
    # SH:
    # Summer = DJF
    # Winter = JJA
    #
    # Can be plotted versus:
    #     - scan position
    #     - zenith angle
    # ============================================================
    
    
    # ------------------------------------------------------------
    # Calculate mean departures
    # ------------------------------------------------------------
    coordinate_type = "zenith" #"scanpos" #"zenith"
    sic_threshold = 0.5

    mean_exp1_summer_south = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity="departure",
        coordinate_type=coordinate_type,
        lat_max=-44,
        season="summer",
        hemisphere="south",sic_threshold=sic_threshold
    )
    
    mean_exp1_winter_south = calculate_mean_quantity_vs_coordinate(
        exp=exp1,quantity="departure",
        coordinate_type=coordinate_type,
        lat_max=-44,
        season="winter",
        hemisphere="south",sic_threshold=sic_threshold
    )
    
    mean_exp2_summer_south = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity="departure",
        coordinate_type=coordinate_type,
        lat_max=-44,
        season="summer",
        hemisphere="south",sic_threshold=sic_threshold
    )
    
    mean_exp2_winter_south = calculate_mean_quantity_vs_coordinate(
        exp=exp2,quantity="departure",
        coordinate_type=coordinate_type,
        lat_max=-44,
        season="winter",
        hemisphere="south",sic_threshold=sic_threshold
    )
    
    
    # ------------------------------------------------------------
    # Define x coordinate and sort data
    # ------------------------------------------------------------
    
    if coordinate_type.lower() == "scanpos":
    
        coordinate_name = "scanpos"
    
        xlabel = "Scan position"
    
        mean_exp1_summer_south = (
            mean_exp1_summer_south.sortby(coordinate_name)
        )
    
        mean_exp1_winter_south = (
            mean_exp1_winter_south.sortby(coordinate_name)
        )
    
        mean_exp2_summer_south = (
            mean_exp2_summer_south.sortby(coordinate_name)
        )
    
        mean_exp2_winter_south = (
            mean_exp2_winter_south.sortby(coordinate_name)
        )
    
    
    elif coordinate_type.lower() == "zenith":
    
        coordinate_name = "zenith"
    
        xlabel = "Zenith angle [°]"
    
        mean_exp1_summer_south = (
            mean_exp1_summer_south.sortby(coordinate_name)
        )
    
        mean_exp1_winter_south = (
            mean_exp1_winter_south.sortby(coordinate_name)
        )
    
        mean_exp2_summer_south = (
            mean_exp2_summer_south.sortby(coordinate_name)
        )
    
        mean_exp2_winter_south = (
            mean_exp2_winter_south.sortby(coordinate_name)
        )
    
    
    else:
    
        raise ValueError(
            "coordinate_type must be 'scanpos' or 'zenith'"
        )
    
    
    # ------------------------------------------------------------
    # Number of channels
    # ------------------------------------------------------------
    
    nchannels = mean_exp1_summer_south.sizes["channel"]
    
    
    # ------------------------------------------------------------
    # Create figure
    #
    # sharex=False so that x-axis tick labels appear
    # in every subplot
    # ------------------------------------------------------------
    
    fig, axes = plt.subplots(
        nchannels,
        1,
        figsize=(14, 4.5 * nchannels),
        sharex=False
    )
    
    axes = np.atleast_1d(axes)
    
    
    # ------------------------------------------------------------
    # Plot each channel
    # ------------------------------------------------------------
    
    for ich, ax in enumerate(axes):
    
        # --------------------------------------------------------
        # Exp1 Summer
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1_summer_south[coordinate_name],
            mean_exp1_summer_south.isel(channel=ich),
            color="darkorange",
            marker="o",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp1: Summer"
        )
    
    
        # --------------------------------------------------------
        # Exp1 Winter
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp1_winter_south[coordinate_name],
            mean_exp1_winter_south.isel(channel=ich),
            color="royalblue",
            marker="o",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp1: Winter"
        )
    
    
        # --------------------------------------------------------
        # Exp2 Summer
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2_summer_south[coordinate_name],
            mean_exp2_summer_south.isel(channel=ich),
            color="crimson",
            marker="s",
            markersize=15,
            linestyle="-",
            linewidth=3,
            label="Exp2: Summer"
        )
    
    
        # --------------------------------------------------------
        # Exp2 Winter
        # --------------------------------------------------------
    
        ax.plot(
            mean_exp2_winter_south[coordinate_name],
            mean_exp2_winter_south.isel(channel=ich),
            color="teal",
            marker="s",
            markersize=15,
            linestyle="--",
            linewidth=3,
            label="Exp2: Winter"
        )
    
    
        # --------------------------------------------------------
        # Zero line
        # --------------------------------------------------------
    
        ax.axhline(
            0,
            color="black",
            linewidth=1
        )
    
    
        # --------------------------------------------------------
        # Channel title
        # --------------------------------------------------------
    
        ax.set_title(
            f"Channel {channel_names[ich]}",
            fontsize=24,
            pad=10
        )
    
    
        # --------------------------------------------------------
        # Tick labels
        # --------------------------------------------------------
    
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=20
        )
    
    
        # --------------------------------------------------------
        # Zenith-specific axis formatting
        # --------------------------------------------------------
    
        if coordinate_type.lower() == "zenith":
    
            ax.set_xlim(
                0,
                60
            )
    
            ax.set_xticks(
                np.arange(
                    0,
                    61,
                    10
                )
            )
    
    
        # --------------------------------------------------------
        # Legend
        # --------------------------------------------------------
    
        ax.legend(
            fontsize=20,
            frameon=False,ncol=2
        )
    
    
    # ------------------------------------------------------------
    # X-axis label ONLY in the last subplot
    # ------------------------------------------------------------
    
    axes[-1].set_xlabel(
        xlabel,
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # Common Y-axis label
    # ------------------------------------------------------------
    
    fig.supylabel(
        "Mean (TBobs − TBsim) [K]",
        fontsize=30
    )
    
    
    # ------------------------------------------------------------
    # Figure title
    # ------------------------------------------------------------
    
    fig.suptitle(
        f"Exp1 vs Exp2 — Summer/Winter — Latitude < 44°S — {xlabel}, SIC >{sic_threshold}",
        fontsize=30,
        y=0.995
    )
    
    
    # ------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------
    
    fig.tight_layout(
        rect=[0, 0, 1, 0.98]
    )
    
    
    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------
    
    fig.savefig(
        os.path.join(
            folder_plot,
            f"Fig6_comparison_exp1_exp2_seasonal_by_channel_{coordinate_type}_SH44_SIC_above_{sic_threshold}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )
    
    
    plt.show()
    
    plt.close(fig)


