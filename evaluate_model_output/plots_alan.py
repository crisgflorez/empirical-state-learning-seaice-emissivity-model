import sys
import os
import xarray as xr  
import numpy as np
import pyodc as odc
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
import sys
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
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import math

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

def polarCentral_set_latlim(lat_lims, ax):
    ax.set_extent([-180, 180, lat_lims[0], lat_lims[1]], ccrs.PlateCarree())
    theta = np.linspace(0, 2*np.pi, 100)
    center, radius = [0.5, 0.5], 0.5 #0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)


def plot_sic_analysis(
    lon_analysis,
    lat_analysis,
    sic_analysis,
    dates,
    output_path,
    experiment="Exp1",
    lat_lims=(50, 90),
    figsize=(24, 20),
    point_size=20
):
    """
    Plot sea-ice concentration maps for multiple dates
    on North Polar Stereographic projections.

    Parameters
    ----------
    lon_analysis : array
        Longitude of fixed-grid cells.
    lat_analysis : array
        Latitude of fixed-grid cells.
    sic_analysis : array
        SIC array with dimensions (grid, lagstep).
    dates : list
        Dates to plot, e.g. ['2024-06-01', ...].
    output_path : str
        Directory where the figure will be saved.
    """

    # ---------------------------------------------------------
    # 1. Find the lagstep corresponding to each requested date
    # ---------------------------------------------------------

    reference_date = pd.Timestamp("2024-04-01")

    lagsteps = sic_analysis["lagstep"].values

    lagstep_dates = (
        reference_date + pd.to_timedelta(lagsteps, unit="D")
    )

    requested_dates = pd.to_datetime(dates)

    indices = lagstep_dates.get_indexer(requested_dates)

    if np.any(indices == -1):
        missing = requested_dates[indices == -1]
        raise ValueError(f"Dates not found: {missing}")

    # ---------------------------------------------------------
    # 2. Select SIC maps
    # ---------------------------------------------------------

    sic_maps = sic_analysis.values[:, indices]

    sic_min = np.nanmin(sic_maps)
    sic_max = np.nanmax(sic_maps)

    norm_ice = Normalize(vmin=sic_min, vmax=sic_max)

    cmap_ice = LinearSegmentedColormap.from_list(
        'ice_cmap',
        [
            (0.0, 0.0, 0.3),
            (0.0, 0.2, 0.6),
            (0.5, 0.7, 1.0),
            (1.0, 1.0, 1.0)
        ],
        N=100
    )

    # ---------------------------------------------------------
    # 3. Figure and axes
    # ---------------------------------------------------------

    n_dates = len(dates)

    ncols = 4
    nrows = int(np.ceil(n_dates / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={
            'projection': ccrs.NorthPolarStereo()
        }
    )

    axes = np.atleast_1d(axes).flatten()

    # ---------------------------------------------------------
    # 4. Base map
    # ---------------------------------------------------------

    def _base_map(ax, title):

        ax.set_extent(
            [-180, 180, lat_lims[0], lat_lims[1]],
            crs=ccrs.PlateCarree()
        )

        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.LAND, facecolor='gray')
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=(0.7, 0.75, 0.8)
        )

        ax.gridlines()
        ax.set_title(title, fontsize=18)

    # ---------------------------------------------------------
    # 5. Plot each SIC map
    # ---------------------------------------------------------

    for i, ax in enumerate(axes):

        if i >= n_dates:
            ax.remove()
            continue

        sc = ax.scatter(
            lon_analysis,
            lat_analysis,
            c=sic_maps[:, i],
            s=point_size,
            cmap=cmap_ice,
            norm=norm_ice,
            transform=ccrs.PlateCarree()
        )

        date_label = requested_dates[i].strftime("%d/%m/%Y")

        _base_map(ax, date_label)

        panel_label = f"{chr(97+i)})"

        ax.text(
            0.01, 0.95,
            panel_label,
            transform=ax.transAxes,
            fontsize=22,
            va='top',
            ha='left'
        )

    # ---------------------------------------------------------
    # 6. Shared colorbar
    # ---------------------------------------------------------

    fig.subplots_adjust(
        bottom=0.10,
        top=0.95,
        wspace=0.05,
        hspace=0.12
    )

    cbar = fig.colorbar(
        sc,
        ax=axes[:n_dates].tolist(),
        orientation='horizontal',
        fraction=0.035,
        pad=0.06,
        aspect=40
    )

    cbar.set_label(
        'Sea Ice Concentration',
        fontsize=20
    )

    cbar.ax.tick_params(labelsize=16)

    # ---------------------------------------------------------
    # 7. Figure title
    # ---------------------------------------------------------

    fig.suptitle(
        f"{experiment} – Sea Ice Concentration",
        fontsize=26,
        fontweight="bold",
        y=0.98
    )

    # ---------------------------------------------------------
    # 8. Save figure
    # ---------------------------------------------------------

    fig.savefig(
        f"{output_path}/SIC_{experiment}_selected_dates.png",
        dpi=300,
        bbox_inches="tight"
    )


    return fig, axes

def plot_monthly_mean_sic(
    lon_analysis,
    lat_analysis,
    sic_analysis,
    output_path,
    fig_name,
    experiment="Exp1",
    months=None,
    figsize=(24, 20),
    point_size=20,
    plot_type="mean",
    point_lons=None,
    point_lats=None,
    sic_reference=None,
    hemisphere="north",
    variable_type="sic",
    property_index=0,
    property_name=None,
    tbobs=None,
    tbobs_reference=None
):
    """
    Plot monthly means of SIC or sea-ice properties,
    or monthly mean differences between two experiments.

    Parameters
    ----------
    sic_analysis : xarray.DataArray
        SIC dataset. For differences, this should be Exp2.

    sic_reference : xarray.DataArray, optional
        Reference SIC dataset (Exp1), used for differences.

    plot_type : str
        'mean' or 'difference'.

    Difference is calculated as Exp2 - Exp1.

    variable_type : 'sic', 'property' or 'property_obs'
    """

    # ---------------------------------------------------------
    # 1. Validate plot type
    # ---------------------------------------------------------

    if plot_type not in ["mean", "difference"]:
        raise ValueError(
            "plot_type must be 'mean' or 'difference'"
        )

    if variable_type not in ["sic", "property", "property_obs"]:
        raise ValueError(
            "variable_type must be 'sic', 'property' or 'property_obs'"
        )

    if variable_type == "property_obs" and tbobs is None:
        raise ValueError(
            "tbobs must be provided when variable_type='property_obs'"
        )
    if plot_type == "difference" and sic_reference is None:
        raise ValueError(
            "sic_reference must be provided for difference plots"
        )
    # Select map projection and default latitude limits
    if hemisphere.lower() == "north":
        projection = ccrs.NorthPolarStereo()
        lat_lims = (50, 90)
        map_extent = [-180, 180, lat_lims[0], lat_lims[1]]

    elif hemisphere.lower() == "south":
        projection = ccrs.SouthPolarStereo()
        lat_lims = (-90, -50)
        map_extent = [-180, 180, lat_lims[0], lat_lims[1]]

    # ---------------------------------------------------------
    # 2. Select time coordinate and variable
    # ---------------------------------------------------------
    reference_date = pd.Timestamp("2024-04-01")

    if variable_type == "sic":

        time_dim = "lagstep"
        variable_label = "Sea Ice Concentration"

        analysis_data = sic_analysis

        if plot_type == "difference":
            reference_data = sic_reference

    elif variable_type == "property":

        time_dim = "step"

        # Select the desired property
        analysis_data = sic_analysis.isel(
            prop=property_index
        )

        if plot_type == "difference":
            reference_data = sic_reference.isel(
                prop=property_index
            )

        if property_name is None:
            variable_label = f"Sea Ice Property {property_index}"
        else:
            variable_label = property_name
            
    elif variable_type == "property_obs":

        # Observation-space property
        analysis_data = sic_analysis

        if plot_type == "difference":
            reference_data = sic_reference

        if property_name is None:
            variable_label = "Sea Ice Property 3 (Obs. space)"
        else:
            variable_label = property_name

    # ---------------------------------------------------------
    # 3. Define dates corresponding to time steps
    # ---------------------------------------------------------
    if variable_type != "property_obs":
        time_steps = analysis_data[time_dim].values

        time_dates = (
            reference_date
            + pd.to_timedelta(time_steps, unit="D")
        )
    else:
        # Dates and fixed-grid indices of satellite observations
        time_dates = tbobs["date_time_fromjd"]
        igrid_obs = tbobs["igrid"]
        if plot_type == "difference":
            # Dates and fixed-grid indices of the reference experiment
            time_dates_reference = tbobs_reference["date_time_fromjd"]
            igrid_obs_reference = tbobs_reference["igrid"]        

    # Default months to plot
    if months is None:
        months = [
            "2024-06", "2024-07", "2024-08", "2024-12",
            "2025-01", "2025-02",
            "2025-06", "2025-07", "2025-08", "2025-12",
            "2026-01", "2026-02"
        ]

    # ---------------------------------------------------------
    # 4. Calculate monthly mean SIC/ sea-ice properties
    # ---------------------------------------------------------
    monthly_values = []
    reference_monthly_values = []

    # Fixed-grid indices
    grid = np.arange(len(lon_analysis))

    def calculate_monthly_obs_mean(property_data, tbobs_data, igrid_data, mask):

        # Select observations belonging to the month
        prop_month = property_data.values[mask.values].squeeze()

        igrid_month = igrid_data.values[mask.values]
        lat_month = tbobs_data["lat"].values[mask.values]
        lon_month = tbobs_data["lon"].values[mask.values]

        # Create a DataFrame with the selected observations
        df = pd.DataFrame({
            "igrid": igrid_month,
            "lat": lat_month,
            "lon": lon_month,
            "property": prop_month
        })

        # Calculate mean property for each grid cell
        df_mean = (
            df.groupby("igrid", as_index=False)
            .agg(
                property=("property", "mean"),
                n_obs=("property", "count"),
                lat=("lat", "first"),
                lon=("lon", "first")
            )
        )

        # Preserve the original fixed-grid ordering
        monthly_mean = (
            df_mean.set_index("igrid")["property"]
            .reindex(grid)
            .values
        )

        return monthly_mean

    for month in months:

        month = pd.Period(month, freq="M")

        if variable_type == "property_obs":

            # ---------------------------------------------
            # Analysis experiment 
            # ---------------------------------------------

            mask = (
                (time_dates.dt.year == month.year)
                & (time_dates.dt.month == month.month)
            )

            monthly_mean = calculate_monthly_obs_mean(
                analysis_data,
                tbobs,
                igrid_obs,
                mask
            )

        else:

            mask = (
                (time_dates.year == month.year)
                & (time_dates.month == month.month)
            )

            monthly_mean = np.nanmean(
                analysis_data.values[:, mask],
                axis=1
            )

        monthly_values.append(monthly_mean)

        # ---------------------------------------------
        # Reference experiment (Exp1)
        # ---------------------------------------------

        if plot_type == "difference":

            if variable_type == "property_obs":

                mask_reference = (
                    (time_dates_reference.dt.year == month.year)
                    & (time_dates_reference.dt.month == month.month)
                )

                monthly_mean_reference = calculate_monthly_obs_mean(
                    reference_data,
                    tbobs_reference,
                    igrid_obs_reference,
                    mask_reference
                )

            else:

                monthly_mean_reference = np.nanmean(
                    reference_data.values[:, mask],
                    axis=1
                )

            reference_monthly_values.append(
                monthly_mean_reference
            )

    monthly_values = np.array(monthly_values).T

    if plot_type == "difference":

        reference_monthly_values = np.array(
            reference_monthly_values
        ).T

        monthly_values = (
            monthly_values - reference_monthly_values
        )

    # ---------------------------------------------------------
    # 5. Normalization and colormap
    # ---------------------------------------------------------

    sic_min = np.nanmin(monthly_values)
    sic_max = np.nanmax(monthly_values)

    if plot_type == "mean":

        norm_ice = Normalize(
            vmin=sic_min,
            vmax=sic_max
        )

        if variable_type == "sic":

            cmap_ice = LinearSegmentedColormap.from_list(
                "ice_cmap",
                [
                    (0.0, 0.0, 0.3),
                    (0.0, 0.2, 0.6),
                    (0.5, 0.7, 1.0),
                    (1.0, 1.0, 1.0)
                ],
                N=100
            )

        elif variable_type in ["property", "property_obs"]:

            colors = [
                (0.0, 0.0, 0.6),
                (0.0, 0.2, 0.8),
                (0.0, 0.4, 1.0),
                (0.2, 0.6, 1.0),
                (0.0, 0.6, 0.4),
                (0.0, 0.8, 0.3),
                (0.2, 0.9, 0.2),
                (0.6, 1.0, 0.2),
                (1.0, 1.0, 0.4),
                (1.0, 0.8, 0.2),
                (1.0, 0.6, 0.0),
                (1.0, 0.4, 0.0),
                (1.0, 0.2, 0.0),
                (0.9, 0.0, 0.0),
                (0.7, 0.0, 0.0),
                (0.5, 0.0, 0.0)
            ]

            cmap_ice = LinearSegmentedColormap.from_list(
                "seaice_properties_cmap",
                colors,
                N=256
            )

        colorbar_label = f"Monthly Mean {variable_label}"
        figure_title = f"{experiment} – {variable_label}"

    else:

        # Position of zero within the colour scale
        zero_pos = (0 - sic_min) / (sic_max - sic_min)

        # Blue - White - Red colormap
        cmap_ice = LinearSegmentedColormap.from_list(
            "blue_white_red",
            [
                (0.0, "navy"),
                (zero_pos, "white"),
                (1.0, "darkred")
            ],
            N=100
        )

        norm_ice = Normalize(
            vmin=sic_min,
            vmax=sic_max
        )

        colorbar_label = (
            f"Monthly Mean {variable_label} Difference "
            "(Exp2 - Exp1)"
        )

        figure_title = (
            f"{variable_label} Difference (Exp2 - Exp1)"
        )
    # ---------------------------------------------------------
    # 4. Figure and axes
    # ---------------------------------------------------------

    ncols = 4
    nrows = int(np.ceil(len(months) / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={
            'projection': projection
        }
    )

    axes = np.atleast_1d(axes).flatten()

    def _base_map(ax, title):

        ax.set_extent(
            map_extent,
            crs=ccrs.PlateCarree()
        )

        # Ocean
        ax.add_feature(
            cfeature.OCEAN,
            facecolor="#CCDAE9",
            zorder=0
        )
        # Land
        ax.add_feature(
            cfeature.LAND,
            facecolor="#938577",
            edgecolor="black",
            linewidth=0.3,
            zorder=1
        )
        # Coastlines
        ax.add_feature(
            cfeature.COASTLINE,
            linewidth=0.6,
            zorder=4
        )
        ax.gridlines(
            linewidth=0.5,
            alpha=0.5
        )
        ax.set_title(title, fontsize=18)


    # ---------------------------------------------------------
    # 5. Plot monthly maps
    # ---------------------------------------------------------

    for i, ax in enumerate(axes):

        if i >= len(months):
            ax.remove()
            continue

        sc = ax.scatter(
            lon_analysis,
            lat_analysis,
            c=monthly_values[:, i],
            s=point_size,
            cmap=cmap_ice,
            norm=norm_ice,
            zorder=3,
            transform=ccrs.PlateCarree()
        )

        month_label = pd.Period(months[i], freq="M").strftime("%B %Y")

        _base_map(ax, month_label)
        # Mark selected fixed-grid cells with crosses
        ax.scatter(
            point_lons,
            point_lats,
            marker="^",
            s=150,
            facecolors="none",
            edgecolors="red",
            linewidths=2,
            transform=ccrs.PlateCarree(),
            zorder=10
)
        ax.text(
            0.01, 0.95,
            f"{chr(97+i)})",
            transform=ax.transAxes,
            fontsize=22,
            va='top',
            ha='left'
        )

    # ---------------------------------------------------------
    # 6. Shared colorbar
    # ---------------------------------------------------------

    fig.subplots_adjust(
        bottom=0.10,
        top=0.95,
        wspace=0.05,
        hspace=0.12
    )

    cbar = fig.colorbar(
        sc,
        ax=axes[:len(months)].tolist(),
        orientation='horizontal',
        fraction=0.035,
        pad=0.06,
        aspect=40
    )

    cbar.set_label(
        colorbar_label,
        fontsize=20
    )

    cbar.ax.tick_params(labelsize=16)
    # ---------------------------------------------------------
    # 7. Figure title
    # ---------------------------------------------------------

    fig.suptitle(
        figure_title,
        fontsize=26,
        fontweight="bold",
        y=0.98
    )
    # ---------------------------------------------------------
    # 7. Save figure
    # ---------------------------------------------------------

    fig.savefig(
        f"{output_path}/{fig_name}",
        dpi=300,
        bbox_inches="tight"
    )

    return fig, axes, monthly_values

def plot_zenith_vs_scanpos(
    mean_zenith_scanpos, 
    folder_plot,
    filename="Mean_zenith_vs_scanpos.png",
    dpi=300
):
    """
    Plot mean zenith angle versus scan position.

    """

    plt.figure(figsize=(8, 6))

    plt.scatter(mean_zenith_scanpos.scanpos,mean_zenith_scanpos.zenith)

    plt.xlabel("Scan position", fontsize=18)
    plt.ylabel("Zenith angle", fontsize=18)
    plt.grid()

    plt.savefig(
        f"{folder_plot}/{filename}",
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


def plot_seasonal_emissivity(
    seasonal_emis,
    points,
    folder_plot,
    season="winter",
    experiment="Exp1",
    channel_labels=None,
    filename=None,
    dpi=300
):
    """
    Plot seasonal sea ice emissivity for selected fixed-grid cells.

    Parameters
    ----------
    seasonal_emis : dict
        Dictionary containing emissivity datasets for each selected point.
    points : dict
        Dictionary containing point information (title and color).
    folder_plot : str
        Folder where the figure will be saved.
    season : str
        Season to plot (e.g. winter, summer, autumn, spring).
    channel_labels : list, optional
        Labels for the different channels.
    filename : str, optional
        Output filename.
    dpi : int
        Resolution of the saved figure.
    """

    if channel_labels is None:
        channel_labels = ["23V", "31V", "50V", "53V", "89V"]

    n_channels = len(channel_labels)

    fig, axes = plt.subplots(
        n_channels,
        1,
        figsize=(13, 3 * n_channels),
        sharex=True
    )

    # Ensure axes is iterable
    axes = np.atleast_1d(axes)

    for ch, ax in enumerate(axes):

        for key, p in points.items():

            emis_ds = seasonal_emis[key][season]

            ax.scatter(
                emis_ds["date_time_fromjd"],
                emis_ds["ice_emis"].isel(channel=ch).values,
                label=p["title"],
                color=p["color"],
                s=15,
                alpha=0.6
            )

        ax.set_ylabel("Sea ice emissivity")
        ax.set_title(channel_labels[ch])
        ax.grid(True, alpha=0.3)

        if ch == 0:
            ax.legend()

    axes[-1].set_xlabel("Date")

    fig.suptitle(
        f"{season.capitalize()} sea ice emissivity at selected fixed-grid cells_{experiment}",
        y=1.01
    )

    fig.autofmt_xdate()
    plt.tight_layout()

    # Save figure
    if filename is None:
        filename = f"{season.capitalize()}_{experiment}_sea_ice_emissivity.png"

    fig.savefig(
        f"{folder_plot}/{filename}",
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

def plot_seasonal_sic(
    sic_seasonal,
    points,
    folder_plot,
    season="winter",
    experiment="Exp1",
    filename=None,
    dpi=300,
    ylim=(-0.05, 1.05)
):
    """
    Plot seasonal sea ice concentration for selected fixed-grid cells.

    Parameters
    ----------
    sic_seasonal : dict
        Dictionary containing seasonal SIC datasets for each selected point.
    points : dict
        Dictionary containing point information (title and color).
    folder_plot : str
        Folder where the figure will be saved.
    season : str
        Season to plot (e.g. winter, summer, autumn, spring).
    filename : str, optional
        Output filename.
    dpi : int
        Resolution of the saved figure.
    ylim : tuple
        Y-axis limits.
    """

    fig, ax = plt.subplots(figsize=(13, 5))

    for key, p in points.items():

        sic_da = sic_seasonal[key][season]

        ax.scatter(
            sic_da["date"],
            sic_da.values,
            label=p["title"],
            color=p["color"],
            s=15,
            alpha=0.6
        )

    ax.set_xlabel("Date")
    ax.set_ylabel("Sea ice concentration")

    ax.set_title(
        f"{season.capitalize()} sea ice concentration at selected fixed-grid cells_{experiment}"
    )

    ax.set_ylim(ylim)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()
    plt.tight_layout()

    # Save figure
    if filename is None:
        filename = f"{season.capitalize()}_{experiment}_sea_ice_concentration.png"

    fig.savefig(
        f"{folder_plot}/{filename}",
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

def calculate_summary_data(
    seasonal_emis,
    seasonal_zenith,
    seasonal_scanpos,
    zenith_adjusted,
    scanpos_all,
    channel_labels=None,
    ice_types=("MYI", "FYI"),
    season="winter"
):
    """
    Calculate all data required for the summary figure.

    Returns
    -------
    dict
        Dictionary containing all pre-calculated data and
        consistent color mappings.
    """

    if channel_labels is None:
        channel_labels = ["23V", "31V", "50V", "53V", "89V"]

    # ==========================================
    # 1. Unique zenith angles and scan positions
    # ==========================================

    zenith_values = np.sort(
        np.unique(zenith_adjusted.values)
    )

    scanpos_values = np.sort(
        np.unique(scanpos_all.values)
    )

    # ==========================================
    # 2. Create consistent color mappings
    # ==========================================

    zenith_colors_array = plt.cm.plasma(
        np.linspace(0, 1, len(zenith_values))
    )

    zenith_colors = {
        zen: zenith_colors_array[i]
        for i, zen in enumerate(zenith_values)
    }

    scanpos_colors_array = plt.cm.plasma(
        np.linspace(0, 1, len(scanpos_values))
    )

    scanpos_colors = {
        sp: scanpos_colors_array[i]
        for i, sp in enumerate(scanpos_values)
    }

    # ==========================================
    # 3. Mean emissivity by zenith angle
    # ==========================================

    mean_by_zenith = {}

    for key in ice_types:

        emis = seasonal_emis[key][season]["ice_emis"]
        zenith = seasonal_zenith[key][season]["zenith"]

        # Overall mean
        overall_mean = emis.mean(
            dim="iobs",
            skipna=True
        )

        # Mean for each available zenith angle
        zenith_means = {}

        zenith_present = np.sort(
            np.unique(zenith.values)
        )

        for zen in zenith_present:

            mask = np.isclose(zenith.values, zen)

            emis_zen = emis.isel(iobs=mask)

            zenith_means[zen] = emis_zen.mean(
                dim="iobs",
                skipna=True
            )

        mean_by_zenith[key] = {
            "overall": overall_mean,
            "groups": zenith_means
        }

    # ==========================================
    # 4. Mean emissivity by scan position
    # ==========================================

    mean_by_scanpos = {}

    for key in ice_types:

        emis = seasonal_emis[key][season]["ice_emis"]
        scanpos = seasonal_scanpos[key][season]['scanpos']

        # Overall mean
        overall_mean = emis.mean(
            dim="iobs",
            skipna=True
        )

        # Mean for each available scan position
        scanpos_means = {}

        scanpos_present = np.sort(
            np.unique(scanpos.values)
        )

        for sp in scanpos_present:

            mask = np.isclose(scanpos.values, sp)

            emis_sp = emis.isel(iobs=mask)

            scanpos_means[sp] = emis_sp.mean(
                dim="iobs",
                skipna=True
            )

        mean_by_scanpos[key] = {
            "overall": overall_mean,
            "groups": scanpos_means
        }

    # ==========================================
    # 5. Mean emissivity at 50V:
    #    Scan position vs zenith angle
    # ==========================================

    channel_50v = channel_labels.index("50V")

    mean_emis_zenith_scanpos = {}

    for key in ice_types:

        emis = (
            seasonal_emis[key][season]["ice_emis"]
            .isel(channel=channel_50v)
        )

        zenith = seasonal_zenith[key][season]['zenith']
        scanpos = seasonal_scanpos[key][season]['scanpos']

        df = pd.DataFrame({
            "emis": emis.values,
            "zenith": zenith.values,
            "scanpos": scanpos.values
        })

        mean_emis_zenith_scanpos[key] = (
            df.groupby(
                ["scanpos", "zenith"],
                as_index=False
            )["emis"]
            .mean()
        )

    # ==========================================
    # 6. Return all calculated data
    # ==========================================

    return {
        "zenith_values": zenith_values,
        "scanpos_values": scanpos_values,

        "zenith_colors": zenith_colors,
        "scanpos_colors": scanpos_colors,

        "scanpos_seasonal": seasonal_scanpos,

        "mean_by_zenith": mean_by_zenith,
        "mean_by_scanpos": mean_by_scanpos,

        "mean_emis_zenith_scanpos":
            mean_emis_zenith_scanpos
    }


# ==================================================
# AUXILIARY FUNCTIONS
# ==================================================

def add_panel_label(ax, label):

    ax.text(
        -0.08, 1.04,
        f"{label})",
        transform=ax.transAxes,
        fontsize=18
    )


def plot_mean_profile(
    ax,
    mean_data,
    channels,
    channel_labels,
    color,
    ylim,
    title,
    group_colors
):
    """
    Plot overall and grouped mean emissivity.

    group_colors ensures consistent colors between MYI and FYI.
    """

    # Overall mean emissivity
    ax.plot(
        channels,
        mean_data["overall"].values,
        marker="o",
        color=color,
        linewidth=3,
        markersize=8,
        label="Overall mean",
        zorder=10
    )

    # Mean emissivity for each zenith angle or scan position
    for value, mean_values in mean_data["groups"].items():

        ax.plot(
            channels,
            mean_values.values,
            color=group_colors[value],
            linewidth=1.5,
            linestyle="--",
            marker="o",
            markersize=3,
            alpha=0.9
        )

    # Axis configuration
    ax.set_xticks(channels)
    ax.set_xticklabels(channel_labels)

    ax.set_ylabel("Emissivity")
    ax.set_ylim(ylim)
    ax.set_title(title)

    ax.grid(True, alpha=0.3)


def create_discrete_colorbar(
    fig,
    ax,
    values,
    colors,
    label,
    fmt="str"
):
    """
    Create a discrete horizontal colorbar using
    a predefined color mapping.
    """

    cmap = ListedColormap([
        colors[value] for value in values
    ])

    norm = BoundaryNorm(
        np.arange(len(values) + 1) - 0.5,
        cmap.N
    )

    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=norm
    )

    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        cax=ax,
        orientation="horizontal",
        ticks=np.arange(len(values))
    )

    if fmt == "zenith":
        tick_labels = [
            f"{value:.2f}" for value in values
        ]

    elif fmt == "integer":
        tick_labels = [
            str(int(value)) for value in values
        ]

    else:
        tick_labels = [
            str(value) for value in values
        ]

    cbar.set_ticklabels(tick_labels)
    cbar.set_label(label, fontsize=16)
    cbar.ax.tick_params(labelsize=16)

    return cbar


# ==================================================
# MAIN SUMMARY FIGURE
# ==================================================

def plot_summary_figure(
    calculated_data,
    points,
    sic_seasonal,
    siprop1_seasonal,
    siprop2_seasonal,
    seasonal_prop_obs,
    seasonal_emis,
    folder_plot,
    channel_labels=None,
    season_markers=None,
    experiment="Exp1",
    filename="Sea_ice_properties_MYI_FYI.png",
    dpi=300
):
    """
    Generate the complete summary figure.

    Panels:
        a) Study points map
        b) Sea ice concentration
        c) Sea ice emissivity
        d) Sea ice properties
        e-f) Mean emissivity by zenith angle
        g-h) Mean emissivity by scan position
        i-j) 50V emissivity: scan position vs zenith angle
    """

    if channel_labels is None:
        channel_labels = [
            "23V", "31V", "50V", "53V", "89V"
        ]

    if season_markers is None:
        season_markers = {
            "winter": "o",
            "summer": "^"
        }

    channels = np.arange(len(channel_labels))

    # Retrieve calculated data
    zenith_values = calculated_data["zenith_values"]
    scanpos_values = calculated_data["scanpos_values"]

    zenith_colors = calculated_data["zenith_colors"]
    scanpos_colors = calculated_data["scanpos_colors"]

    scanpos_seasonal = calculated_data["scanpos_seasonal"]

    mean_by_zenith = calculated_data["mean_by_zenith"]
    mean_by_scanpos = calculated_data["mean_by_scanpos"]

    mean_emis_zenith_scanpos = (
        calculated_data["mean_emis_zenith_scanpos"]
    )

    plt.rcParams.update({
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "axes.labelsize": 16,
        "axes.titlesize": 16
    })

    # ==========================================
    # FIGURE LAYOUT: 8 ROWS x 2 COLUMNS
    # ==========================================

    fig = plt.figure(figsize=(20, 32))

    gs = fig.add_gridspec(
        8, 2,
        width_ratios=[1.2, 1],
        height_ratios=[
            1, 1, 0.8, 0.025,
            0.8, 0.025, 0.8, 0.025
        ],
        hspace=0.40,
        wspace=0.20
    )

    # ==========================================
    # a) MAP
    # ==========================================

    ax_map = fig.add_subplot(
        gs[0, 0],
        projection=ccrs.NorthPolarStereo()
    )

    polarCentral_set_latlim([50, 90], ax_map)

    ax_map.add_feature(cfeature.COASTLINE)
    ax_map.add_feature(
        cfeature.LAND,
        facecolor="gray"
    )
    ax_map.add_feature(
        cfeature.OCEAN,
        facecolor=(0.7, 0.75, 0.8)
    )

    ax_map.gridlines()

    for p in points.values():

        lon_pt, lat_pt = p["coord"]

        ax_map.plot(
            lon_pt,
            lat_pt,
            "o",
            color=p["color"],
            markersize=8,
            transform=ccrs.PlateCarree()
        )

    ax_map.set_title("Study points in the Arctic")

    add_panel_label(ax_map, "a")

    # ==========================================
    # b) SEA ICE CONCENTRATION
    # ==========================================

    ax_sic = fig.add_subplot(gs[0, 1])

    for key, p in points.items():

        for season in ["winter", "summer"]:

            sic_da = sic_seasonal[key][season]

            ax_sic.scatter(
                sic_da["date"].values,
                sic_da.values,
                color=p["color"],
                marker=season_markers[season],
                s=20,
                alpha=0.6
            )

    ax_sic.set_title("Sea ice concentration")
    ax_sic.set_ylabel("Sea ice concentration")
    ax_sic.set_xlabel("Date")

    ax_sic.set_ylim(-0.05, 1.05)
    ax_sic.set_yticks(np.arange(0, 1.1, 0.1))

    ax_sic.grid(True, alpha=0.3)

    add_panel_label(ax_sic, "b")

    # ==========================================
    # c) SEA ICE EMISSIVITY
    # ==========================================

    gs_emis = gs[1, 0].subgridspec(
        len(channel_labels),
        1,
        hspace=0.3
    )

    axes_emis = [
        fig.add_subplot(gs_emis[ch, 0])
        for ch in range(len(channel_labels))
    ]

    for ch, ax in enumerate(axes_emis):

        for key, p in points.items():

            for season in ["winter", "summer"]:

                emis_ds = seasonal_emis[key][season]

                ax.scatter(
                    emis_ds["date_time_fromjd"].values,
                    emis_ds["ice_emis"].isel(
                        channel=ch
                    ).values,
                    color=p["color"],
                    marker=season_markers[season],
                    s=12,
                    alpha=0.5
                )

        ax.set_title(
            channel_labels[ch],
            loc="center",
            fontsize=10,
            pad=5
        )

        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

        if ch != len(channel_labels) - 1:
            ax.tick_params(labelbottom=False)

    fig.text(
        0.055,
        0.64,
        "Emissivity",
        va="center",
        rotation="vertical",
        fontsize=16
    )

    axes_emis[-1].set_xlabel("Date")

    add_panel_label(axes_emis[0], "c")

    axes_emis[0].text(
        0.5,
        1.35,
        "Sea ice emissivity",
        transform=axes_emis[0].transAxes,
        fontsize=14,
        ha="center",
        va="bottom"
    )

    # ==========================================
    # d) SCAN POSITION
    # ==========================================
    #ax_scanpos = fig.add_subplot(gs[1, 1])

    #for key, p in points.items():

    #    for season in ["winter", "summer"]:

    #        data = scanpos_seasonal[key][season]

    #        ax_scanpos.scatter(
    #            data["date"].values,
    #            data["scanpos"].values,
    #            color=p["color"],
    #            marker=season_markers[season],
    #           s=12,
    #            alpha=0.5
    #        )

    #ax_scanpos.set_title("Scan position")
    #ax_scanpos.set_xlabel("Date")
    #ax_scanpos.set_ylabel("Scan position")

    #ax_scanpos.grid(True, alpha=0.3)

    #add_panel_label(ax_scanpos, "d")

    # ==========================================
    # d) SEA ICE PROPERTIES
    # ==========================================

    gs_siprop = gs[1, 1].subgridspec(
        3, 1,
        hspace=0.30
    )

    axes_siprop = [
        fig.add_subplot(gs_siprop[i, 0])
        for i in range(3)
    ]

    property_titles = [
        "Sea ice property 1",
        "Sea ice property 2",
        "Sea ice property 3 (observation space)"
    ]

    for i, ax in enumerate(axes_siprop):

        for key, p in points.items():

            # Select the data for each property
            if i == 0:
                seasonal_data = siprop1_seasonal[key]

            elif i == 1:
                seasonal_data = siprop2_seasonal[key]

            else:
                seasonal_data = seasonal_prop_obs[key]

            # Plot winter and summer observations
            for season in ["winter", "summer"]:

                data = seasonal_data[season]

                if i == 2:
                    dates = data["date"].values
                    values = data["prop_obs"]["properties"].values.reshape(-1)
                else:
                    dates = data["date"].values
                    values = data.values

                ax.scatter(
                    dates,
                    values,
                    color=p["color"],
                    marker="o",
                    s=20,
                    alpha=0.6
                )

        ax.set_title(property_titles[i], fontsize=10, pad=5)
        ax.grid(True, alpha=0.3)

        # Hide x-axis tick labels on the first two subplots
        if i != 2:
            ax.tick_params(labelbottom=False)

        # Panel label only on the first subplot
        if i == 0:
            add_panel_label(ax, "d")

    axes_siprop[-1].set_xlabel("Date")

    fig.text(
        0.53, 0.64,
        "Sea ice properties",
        va="center",
        rotation="vertical",
        fontsize=16
    )

    add_panel_label(ax_siprop, "d")

    # ==========================================
    # e) AND f) MEAN EMISSIVITY BY ZENITH
    # ==========================================

    ax_myi = fig.add_subplot(gs[2, 0])
    ax_fyi = fig.add_subplot(gs[2, 1])

    # MYI
    plot_mean_profile(
        ax=ax_myi,
        mean_data=mean_by_zenith["MYI"],
        channels=channels,
        channel_labels=channel_labels,
        color=points["MYI"]["color"],
        ylim=(0.6, 1),
        title="MYI - Winter mean emissivity",
        group_colors=zenith_colors
    )

    add_panel_label(ax_myi, "e")

    # FYI
    plot_mean_profile(
        ax=ax_fyi,
        mean_data=mean_by_zenith["FYI"],
        channels=channels,
        channel_labels=channel_labels,
        color=points["FYI"]["color"],
        ylim=(0.94, 1),
        title="FYI - Winter mean emissivity",
        group_colors=zenith_colors
    )

    add_panel_label(ax_fyi, "f")

    # ==========================================
    # COMMON ZENITH COLORBAR
    # ==========================================

    cbar_zenith_ax = fig.add_subplot(gs[3, :])

    create_discrete_colorbar(
        fig=fig,
        ax=cbar_zenith_ax,
        values=zenith_values,
        colors=zenith_colors,
        label="Reference zenith angle (°)",
        fmt="zenith"
    )

    # ==========================================
    # g) AND h) MEAN EMISSIVITY BY SCAN POSITION
    # ==========================================

    ax_myi_sp = fig.add_subplot(gs[4, 0])
    ax_fyi_sp = fig.add_subplot(gs[4, 1])

    # MYI
    plot_mean_profile(
        ax=ax_myi_sp,
        mean_data=mean_by_scanpos["MYI"],
        channels=channels,
        channel_labels=channel_labels,
        color=points["MYI"]["color"],
        ylim=(0.6, 1),
        title="MYI - Winter mean emissivity by scan position",
        group_colors=scanpos_colors
    )

    add_panel_label(ax_myi_sp, "g")

    # FYI
    plot_mean_profile(
        ax=ax_fyi_sp,
        mean_data=mean_by_scanpos["FYI"],
        channels=channels,
        channel_labels=channel_labels,
        color=points["FYI"]["color"],
        ylim=(0.94, 1),
        title="FYI - Winter mean emissivity by scan position",
        group_colors=scanpos_colors
    )

    add_panel_label(ax_fyi_sp, "h")

    # ==========================================
    # COMMON SCAN POSITION COLORBAR
    # ==========================================

    cbar_scanpos_ax = fig.add_subplot(gs[5, :])

    create_discrete_colorbar(
        fig=fig,
        ax=cbar_scanpos_ax,
        values=scanpos_values,
        colors=scanpos_colors,
        label="Scan position",
        fmt="integer"
    )

    # ==========================================
    # i) AND j) 50V:
    # SCAN POSITION VS ZENITH ANGLE
    # ==========================================

    ax_myi_zsp = fig.add_subplot(gs[6, 0])
    ax_fyi_zsp = fig.add_subplot(gs[6, 1])

    scatter_plots = {}

    for key, ax, label in [
        ("MYI", ax_myi_zsp, "i"),
        ("FYI", ax_fyi_zsp, "j")
    ]:

        df = mean_emis_zenith_scanpos[key]

        # Independent color limits for MYI and FYI
        vmin = df["emis"].min()
        vmax = df["emis"].max()

        scatter_plots[key] = ax.scatter(
            df["scanpos"],
            df["zenith"],
            c=df["emis"],
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
            s=70,
            edgecolors="black",
            linewidths=0.4
        )

        ax.set_xlabel("Scan position")
        ax.set_ylabel("Zenith angle (°)")

        ax.set_ylim(0, 60)
        ax.set_xticks(np.arange(1, 31, 2))

        ax.set_title(f"{key} - 50V")
        ax.grid(True, alpha=0.3)

        add_panel_label(ax, label)

    # ==========================================
    # INDIVIDUAL COLORBARS FOR MYI AND FYI
    # ==========================================

    for key, col in [("MYI", 0), ("FYI", 1)]:

        cbar_ax = fig.add_subplot(gs[7, col])

        cbar = fig.colorbar(
            scatter_plots[key],
            cax=cbar_ax,
            orientation="horizontal"
        )

        cbar.set_label(
            "Mean emissivity (50V)",
            fontsize=14
        )

        cbar.ax.tick_params(labelsize=12)

    # ==========================================
    # COMMON LEGEND
    # ==========================================

    legend_elements = [
        Line2D(
            [0], [0],
            color=points["MYI"]["color"],
            marker="o",
            linestyle="None",
            markersize=7,
            label="MYI"
        ),

        Line2D(
            [0], [0],
            color=points["FYI"]["color"],
            marker="o",
            linestyle="None",
            markersize=7,
            label="FYI"
        ),

        Line2D(
            [0], [0],
            color="black",
            marker="o",
            linestyle="None",
            markersize=7,
            label="Winter"
        ),

        Line2D(
            [0], [0],
            color="black",
            marker="^",
            linestyle="None",
            markersize=7,
            label="Summer"
        )
    ]

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.98),
        frameon=False,
        fontsize=18
    )

    # ==========================================
    # FINAL FIGURE CONFIGURATION
    # ==========================================

    fig.suptitle(
        f"{experiment}_Sea ice properties and observation geometry "
        "at selected grid cells",
        fontsize=20,
        y=1.00
    )

    fig.subplots_adjust(
        top=0.93,
        bottom=0.10,
        left=0.08,
        right=0.97
    )

    # Save figure
    fig.savefig(
        f"{folder_plot}/{experiment}_{filename}",
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

def plot_emis_level_maps(
    emis_by_level,
    levels,
    output_path,
    filename,
    level_type="zenith",
    plot_type="emissivity",
    experiment="Exp1",
    channel_frequency="23V",
    hemisphere="north",
    season="winter",
    lat_lims=None,
    ncols=5,
    figsize=None,
    point_size=20,
    cmap="viridis"
):
    """
    Plot mean sea-ice emissivity or observation counts
    for different zenith reference angles or scan positions.

    Parameters
    ----------
    emis_by_level : dict
        Dictionary containing one DataFrame per level.
        Each DataFrame must contain:
        'lat', 'lon', 'emis' and 'n_obs'.

    levels : array
        Zenith reference angles or scan positions.

    output_path : str
        Output directory.

    filename : str
        Output filename.

    level_type : str
        'zenith' or 'scanpos'.

    plot_type : str
        'emissivity' or 'counts'.

    experiment : str
        Experiment name.

    channel_frequency : str
        Channel label, e.g. '23V'.

    hemisphere : str
        'north' or 'south'.

    season : str
        'winter' or 'summer'.

    lat_lims : tuple, optional
        Latitude limits.

    ncols : int
        Number of columns.

    figsize : tuple, optional
        Figure size. If None, calculated automatically.

    point_size : float
        Scatter point size.

    cmap : str
        Matplotlib colormap.
    """

    # ---------------------------------------------------------
    # 1. Validate parameters
    # ---------------------------------------------------------

    hemisphere = hemisphere.lower()

    if level_type not in ["zenith", "scanpos"]:
        raise ValueError(
            "level_type must be 'zenith' or 'scanpos'"
        )

    if plot_type not in ["emissivity", "counts"]:
        raise ValueError(
            "plot_type must be 'emissivity' or 'counts'"
        )

    if hemisphere == "north":

        projection = ccrs.NorthPolarStereo()

        if lat_lims is None:
            lat_lims = (50, 90)

        region_name = "Arctic"

    elif hemisphere == "south":

        projection = ccrs.SouthPolarStereo()

        if lat_lims is None:
            lat_lims = (-90, -50)

        region_name = "Antarctic"

    else:
        raise ValueError(
            "hemisphere must be either 'north' or 'south'"
        )

    # ---------------------------------------------------------
    # 2. Determine number of rows and figure size
    # ---------------------------------------------------------

    nlevels = len(levels)
    nrows = math.ceil(nlevels / ncols)

    if figsize is None:
        figsize = (24, 4.8 * nrows)

    # ---------------------------------------------------------
    # 3. Select variable and calculate common colour limits
    # ---------------------------------------------------------

    if plot_type == "emissivity":

        variable = "emis"

        colorbar_label = (
            f"Mean sea-ice emissivity ch={channel_frequency}"
        )

        plot_title = (
            f"Mean Sea-Ice Emissivity ch={channel_frequency}"
        )
        all_values = pd.concat(
            [
                emis_by_level[level][variable]
                for level in levels
            ]
        ).dropna()        
        # Linear colour scale
        norm = Normalize(
            vmin=all_values.min(),
            vmax=all_values.max()
        )        

    else:

        variable = "n_obs"

        colorbar_label = "Number of observations"

        plot_title = (
            f"Number of Observations ({channel_frequency})"
        )
        all_values = pd.concat(
            [
                emis_by_level[level][variable]
                for level in levels
            ]
        ).dropna()        
        norm = LogNorm(
            vmin=all_values.min(),
            vmax=all_values.max()
        )

    # ---------------------------------------------------------
    # 4. Figure and axes
    # ---------------------------------------------------------

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        subplot_kw={"projection": projection},
        squeeze=False
    )

    axes = axes.flatten()

    # ---------------------------------------------------------
    # 5. Base map
    # ---------------------------------------------------------

    def _base_map(ax, title):

        ax.set_extent(
            [-180, 180, lat_lims[0], lat_lims[1]],
            crs=ccrs.PlateCarree()
        )

        # Ocean
        ax.add_feature(
            cfeature.OCEAN,
            facecolor="#CCDAE9",
            zorder=0
        )

        # Land
        ax.add_feature(
            cfeature.LAND,
            facecolor="#938577",
            edgecolor="black",
            linewidth=0.3,
            zorder=1
        )

        # Coastlines
        ax.add_feature(
            cfeature.COASTLINE,
            linewidth=0.6,
            zorder=4
        )

        ax.gridlines(
            linewidth=0.5,
            alpha=0.5
        )

        ax.set_title(title, fontsize=17)

    # ---------------------------------------------------------
    # 6. Panel labels
    # ---------------------------------------------------------

    def panel_label(n):

        label = ""

        while n >= 0:
            label = chr(n % 26 + 97) + label
            n = n // 26 - 1

        return f"({label})"

    # ---------------------------------------------------------
    # 7. Plot each level
    # ---------------------------------------------------------

    for i, level in enumerate(levels):

        ax = axes[i]

        df = emis_by_level[level].dropna(
            subset=["lat", "lon", variable]
        )

        sc = ax.scatter(
            df["lon"],
            df["lat"],
            c=df[variable],
            s=point_size,
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            zorder=3
        )

        # Panel title
        if level_type == "zenith":

            panel_title = (
                f"Zenith reference = {level:.2f}°"
            )

        else:

            panel_title = (
                f"Scan position = {level}"
            )

        _base_map(ax, panel_title)

        # Panel label
        ax.text(
            0.01,
            0.95,
            panel_label(i),
            transform=ax.transAxes,
            fontsize=21,
            va="top",
            ha="left"
        )

    # Hide unused axes
    for ax in axes[nlevels:]:
        ax.set_visible(False)

    # ---------------------------------------------------------
    # 8. Shared colourbar
    # ---------------------------------------------------------

    fig.subplots_adjust(
        bottom=0.08,
        top=0.94,
        wspace=0.05,
        hspace=0.18
    )

    cbar = fig.colorbar(
        sc,
        ax=axes[:nlevels].tolist(),
        orientation="horizontal",
        fraction=0.025,
        pad=0.04,
        aspect=40
    )

    cbar.set_label(
        colorbar_label,
        fontsize=21
    )

    cbar.ax.tick_params(labelsize=19)

    # ---------------------------------------------------------
    # 9. Figure title
    # ---------------------------------------------------------

    if level_type == "zenith":
        parameter_name = "Zenith Angle"
    else:
        parameter_name = "Scan Position"

    fig.suptitle(
        f"{experiment} – {region_name} "
        f"{season.capitalize()} {plot_title} "
        f"by {parameter_name}",
        fontsize=23,
        fontweight="bold",
        y=0.98
    )

    # ---------------------------------------------------------
    # 10. Save figure
    # ---------------------------------------------------------

    fig.savefig(
        f"{output_path}/{filename}",
        dpi=300,
        bbox_inches="tight"
    )

    return fig, axes



def plot_emis_zenith_counts(
    emis_by_zenith,
    zenith_levels,
    output_path,
    filename,
    experiment="Exp1",
    channel_frequency="23V",
    hemisphere="north",
    season="winter",
    lat_lims=None,
    figsize=(24, 16),
    point_size=20,
    cmap="viridis"
):
    """
    Plot the number of observations used to calculate mean
    sea-ice emissivity for each grid cell and zenith level.
    """

    # ---------------------------------------------------------
    # 1. Select hemisphere and projection
    # ---------------------------------------------------------

    hemisphere = hemisphere.lower()

    if hemisphere == "north":
        projection = ccrs.NorthPolarStereo()
        if lat_lims is None:
            lat_lims = (50, 90)
        region_name = "Arctic"

    elif hemisphere == "south":
        projection = ccrs.SouthPolarStereo()
        if lat_lims is None:
            lat_lims = (-90, -50)
        region_name = "Antarctic"

    else:
        raise ValueError(
            "hemisphere must be either 'north' or 'south'"
        )

    # ---------------------------------------------------------
    # 2. Calculate common colour limits
    # ---------------------------------------------------------

    all_counts = pd.concat(
        [emis_by_zenith[level]["n_obs"] for level in zenith_levels]
    )

    norm_counts = Normalize(
        vmin=all_counts.min(),
        vmax=all_counts.max()
    )
    #norm_counts = LogNorm(
    #    vmin=max(1, all_counts.min()),
    #    vmax=all_counts.max()
    #)
    # ---------------------------------------------------------
    # 3. Figure and axes
    # ---------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        5,
        figsize=figsize,
        subplot_kw={"projection": projection}
    )

    axes = axes.flatten()

    # ---------------------------------------------------------
    # 4. Base map
    # ---------------------------------------------------------

    def _base_map(ax, title):

        ax.set_extent(
            [-180, 180, lat_lims[0], lat_lims[1]],
            crs=ccrs.PlateCarree()
        )

        ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
        ax.add_feature(cfeature.LAND, facecolor="gray")
        ax.add_feature(
            cfeature.OCEAN,
            facecolor=(0.7, 0.75, 0.8)
        )

        ax.gridlines(
            linewidth=0.5,
            alpha=0.5
        )

        ax.set_title(title, fontsize=17)

    # ---------------------------------------------------------
    # 5. Plot each zenith level
    # ---------------------------------------------------------

    for i, zenith_level in enumerate(zenith_levels):

        ax = axes[i]

        df = emis_by_zenith[zenith_level].dropna(
            subset=["lat", "lon", "n_obs"]
        )

        sc = ax.scatter(
            df["lon"],
            df["lat"],
            c=df["n_obs"],
            s=point_size,
            cmap=cmap,
            norm=norm_counts,
            transform=ccrs.PlateCarree()
        )

        _base_map(
            ax,
            f"Zenith reference = {zenith_level:.2f}°"
        )

        ax.text(
            0.01,
            0.95,
            f"{chr(97+i)})",
            transform=ax.transAxes,
            fontsize=22,
            va="top",
            ha="left"
        )

    # ---------------------------------------------------------
    # 6. Shared colourbar
    # ---------------------------------------------------------

    fig.subplots_adjust(
        bottom=0.10,
        top=0.93,
        wspace=0.05,
        hspace=0.15
    )

    cbar = fig.colorbar(
        sc,
        ax=axes.tolist(),
        orientation="horizontal",
        fraction=0.035,
        pad=0.06,
        aspect=40
    )

    cbar.set_label(
        "Number of observations",
        fontsize=20
    )

    cbar.ax.tick_params(labelsize=16)

    # ---------------------------------------------------------
    # 7. Figure title
    # ---------------------------------------------------------

    fig.suptitle(
        f"{experiment} – {region_name} {season.capitalize()} "
        f"Number of Observations ({channel_frequency})",
        fontsize=24,
        fontweight="bold",
        y=0.98
    )

    # ---------------------------------------------------------
    # 8. Save figure
    # ---------------------------------------------------------

    fig.savefig(
        f"{output_path}/{filename}",
        dpi=300,
        bbox_inches="tight"
    )

    return fig, axes

def plot_properties_with_obs_column(
    seaice_properties_ds,
    seaice_sic_ds,
    properties_obs_ds,
    tbobs_ds,
    days,
    days_labels,       # ISO format YYYY-MM-DD for filtering
    days_titles,       # titles for subplots, e.g. "01/04/2024"
    output_path=".",
    lat_lims=(50, 90),
    figsize=(18, 20),
    point_size=20,
    sic_threshold=0.2
):
    """
    Plot two sea-ice properties on the grid for consecutive days, plus a third column
    with observation-based property values for the same days. Uses a common colorbar.
    """
    
    # ----------------------
    # 1. Extract coordinates
    # ----------------------
    lon_grid = seaice_properties_ds.lon.values
    lat_grid = seaice_properties_ds.lat.values
    
    # ----------------------
    # 2. Apply SIC mask to grid properties
    # ----------------------
    prop1_values_masked_list = []
    prop2_values_masked_list = []
    
    for day in days:
        sic = seaice_sic_ds.seaice.isel(lagstep=day).values
        mask = sic > sic_threshold
        prop1_values_masked_list.append(seaice_properties_ds.properties.isel(prop=0, step=day).values[mask])
        prop2_values_masked_list.append(seaice_properties_ds.properties.isel(prop=1, step=day).values[mask])
    
    # ----------------------
    # 3. Filter observations by day and store values
    # ----------------------
    prop_obs_masked_list = []
    for day_label in days_labels:
        target_date = np.datetime64(day_label)
        day_mask = tbobs_ds.date_time_fromjd.dt.floor('D') == target_date
        obs_indices = np.where(day_mask)[0]
        prop_obs_values = properties_obs_ds.properties.isel(iobs=obs_indices).values
        prop_obs_masked_list.append((prop_obs_values, obs_indices))
    
    # ----------------------
    # 4. Determine global min/max for normalization
    # ----------------------
    all_vals = np.concatenate(prop1_values_masked_list + prop2_values_masked_list +
                              [vals.ravel() for vals, idx in prop_obs_masked_list])
    global_min = np.nanmin(all_vals)
    global_max = np.nanmax(all_vals)
    
    norm = Normalize(vmin=global_min, vmax=global_max)
    
    # ----------------------
    # 5. Colormap
    # ----------------------
    colors = [
        (0.0, 0.0, 0.6), (0.0, 0.2, 0.8), (0.0, 0.4, 1.0), (0.2, 0.6, 1.0),
        (0.0, 0.6, 0.4), (0.0, 0.8, 0.3), (0.2, 0.9, 0.2), (0.6, 1.0, 0.2),
        (1.0, 1.0, 0.4), (1.0, 0.8, 0.2), (1.0, 0.6, 0.0), (1.0, 0.4, 0.0),
        (1.0, 0.2, 0.0), (0.9, 0.0, 0.0), (0.7, 0.0, 0.0), (0.5, 0.0, 0.0)
    ]
    cmap = LinearSegmentedColormap.from_list("seaice_properties_cmap", colors, N=256)
    
    # ----------------------
    # 6. Create figure and axes
    # ----------------------
    nrows = len(days)
    ncols = 3
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, subplot_kw={'projection': ccrs.NorthPolarStereo()})
    
    letters = iter(ascii_lowercase)
    
    # ----------------------
    # 7. Plot loop
    # ----------------------
    for row, day in enumerate(days):
        for col in range(ncols):
            ax = axes[row, col]
            ax.set_extent([-180, 180, lat_lims[0], lat_lims[1]], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE)
            ax.add_feature(cfeature.LAND, facecolor='gray')
            ax.add_feature(cfeature.OCEAN, facecolor=(0.7,0.75,0.8))
            ax.gridlines()
            
            # Grid properties
            if col == 0:
                data = seaice_properties_ds.properties.isel(prop=0, step=day).values
                mask = seaice_sic_ds.seaice.isel(lagstep=day).values > sic_threshold
                data[~mask] = np.nan
                sc = ax.scatter(lon_grid, lat_grid, c=data, s=point_size, cmap=cmap, norm=norm, transform=ccrs.PlateCarree())

            elif col == 1:
                data = seaice_properties_ds.properties.isel(prop=1, step=day).values
                mask = seaice_sic_ds.seaice.isel(lagstep=day).values > sic_threshold
                data[~mask] = np.nan
                sc = ax.scatter(lon_grid, lat_grid, c=data, s=point_size, cmap=cmap, norm=norm, transform=ccrs.PlateCarree())

            # Observation column
            else:
                prop_obs_values, obs_indices = prop_obs_masked_list[day]
                data =  prop_obs_values
                lon = tbobs_ds.lon.isel(iobs=obs_indices).values
                lat = tbobs_ds.lat.isel(iobs=obs_indices).values
            
                sc = ax.scatter(lon, lat, c=data, s=point_size, cmap=cmap, norm=norm, transform=ccrs.PlateCarree())
            
            # Title
            if col < 2:
                ax.set_title(f"Property {col+1} (grid space) \n{days_titles[row]}", fontsize=24)
            else:
                ax.set_title(f"Property 3 (obs. space) \n{days_titles[row]}", fontsize=24)
            
            # Subplot letter
            ax.text(0.01, 0.95, f"{next(letters)})", transform=ax.transAxes,
                    fontsize=22, va='top', ha='left')
    
    # ----------------------
    # 8. Shared colorbar for all subplots
    # ----------------------
    cbar_ax = fig.add_axes([0.25, 0.07, 0.5, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax, orientation='horizontal')
    cb.set_label("Property value", fontsize=24)
    cb.ax.tick_params(labelsize=22)
    
    # ----------------------
    # 9. Save figure
    # ----------------------
    fig.savefig(f"{output_path}/3seaice_properties.png", dpi=300, bbox_inches="tight")
    
    return fig, axes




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
    experiments["exp1"]["tag"], datasets=["ice_emis","seaice","tbobs", "tbsim","properties_grid", "properties_obs"]
)

exp2 = load_experiment(
    experiments["exp2"]["folder"],
    experiments["exp2"]["tag"], datasets=["ice_emis","seaice","tbobs", "tbsim","properties_grid","properties_obs"]
)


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

#plot_zenith_vs_scanpos(
#    mean_zenith_scanpos,
#    folder_plot=folder_plot
#)


mask = scanpos_all == 2

zenith_scanpos1 = zenith_all.where(mask, drop=True)

unique_zenith = np.unique(zenith_scanpos1.values)

print(f"Number of unique zenith values: {len(unique_zenith)}")
print(unique_zenith)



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


zenith_adjusted = xr.DataArray(
    [scanpos_to_zenith[sp] for sp in scanpos_all.values],
    dims=scanpos_all.dims,
    coords=scanpos_all.coords,
    name="zenith_adjusted"
)



grid_lat = exp1["seaice"]["lat"].values
grid_lon = exp1["seaice"]["lon"].values

points = {
    "MYI": {
        "coord": (-102, 82),
        "title": "Multi-year ice",
        "color": "tab:blue"
    },
    "FYI": {
        "coord": (129, 75),
        "title": "First-year ice",
        "color": "tab:orange"
    }
}

R = 6371.0

for key, p in points.items():

    lon_pt, lat_pt = p["coord"]

    # Convert to radians
    lat1 = np.radians(lat_pt)
    lon1 = np.radians(lon_pt)

    lat2 = np.radians(grid_lat)
    lon2 = np.radians(grid_lon)

    # Diferencias de coordenadas
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    # Distancia Haversine
    a = (
        np.sin(dlat / 2)**2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    )

    distance = 2 * R * np.arcsin(np.sqrt(a))

    p["igrid"] = int(np.nanargmin(distance))


dates = [
    "2024-06-01",
    "2024-07-01",
    "2024-08-01",
    "2024-12-01",
    "2025-01-01",
    "2025-02-01",
    "2025-06-01",
    "2025-07-01",
    "2025-08-01",
    "2025-12-01",
    "2026-01-01",
    "2026-02-01"
]

fig, axes = plot_sic_analysis(
    lon_analysis=exp1["seaice"]["lon"].values,
    lat_analysis=exp1["seaice"]["lat"].values,
    sic_analysis=exp1["seaice"]["seaice"],
    dates=dates,
    output_path=folder_plot,
    experiment="Exp1",
    lat_lims=(50, 90),
    figsize=(24, 20),
    point_size=20
)

fig, axes = plot_sic_analysis(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["seaice"]["seaice"],
    dates=dates,
    output_path=folder_plot,
    experiment="Exp2",
    lat_lims=(50, 90),
    figsize=(24, 20),
    point_size=20
)


grid_points = [points['FYI']['igrid'], points['MYI']['igrid']]

point_lons = exp1["seaice"]["lon"].sel(grid=grid_points).values
point_lats = exp1["seaice"]["lat"].sel(grid=grid_points).values


###Plots SIC
fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp1["seaice"]["lon"].values,
    lat_analysis=exp1["seaice"]["lat"].values,
    sic_analysis=exp1["seaice"]["seaice"],
    output_path=folder_plot,
    fig_name="fig1_SIC_exp1_monthly_mean_selected_months_Arctic.png",
    experiment="Exp1",
    variable_type="sic",
    plot_type="mean",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp2 = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["seaice"]["seaice"],
    output_path=folder_plot,
    fig_name="fig2_SIC_exp2_monthly_mean_selected_months_Arctic.png",
    experiment="Exp2",
    variable_type="sic",
    plot_type="mean",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_diff = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["seaice"]["seaice"],
    sic_reference=exp1["seaice"]["seaice"],
    output_path=folder_plot,
    fig_name="fig3_SIC_difference_exp2_minus_exp1.png",
    experiment="Exp2 - Exp1",
    variable_type="sic",
    plot_type="difference",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp1["seaice"]["lon"].values,
    lat_analysis=exp1["seaice"]["lat"].values,
    sic_analysis=exp1["seaice"]["seaice"],
    output_path=folder_plot,
    fig_name="fig1_SIC_exp1_monthly_mean_selected_months_Antarctica.png",
    experiment="Exp1",
    variable_type="sic",
    plot_type="mean",
    point_lons=None,
    point_lats=None,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp2 = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["seaice"]["seaice"],
    output_path=folder_plot,
    fig_name="fig2_SIC_exp2_monthly_mean_selected_months_Antarctica.png",
    experiment="Exp2",
    variable_type="sic",
    plot_type="mean",
    point_lons=None,
    point_lats=None,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_diff = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["seaice"]["seaice"],
    sic_reference=exp1["seaice"]["seaice"],
    output_path=folder_plot,
    fig_name="fig3_SIC_difference_exp2_minus_exp1_Antarctica.png",
    experiment="Exp2 - Exp1",
    variable_type="sic",
    plot_type="difference",
    point_lons=None,
    point_lats=None,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

###Plots sea ice properties
##Properties in grid space
#North hemisphere
fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp1["properties_grid"]["lon"].values,
    lat_analysis=exp1["properties_grid"]["lat"].values,
    sic_analysis=exp1["properties_grid"]["properties"],
    output_path=folder_plot,
    fig_name="fig1_seaice_prop2_exp1_monthly_mean_selected_months_Arctic.png",
    experiment="Exp1",
    variable_type="property",
    property_index=1,
    property_name="Sea ice property 2 (grid space)",
    plot_type="mean",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp2 = plot_monthly_mean_sic(
    lon_analysis=exp2["properties_grid"]["lon"].values,
    lat_analysis=exp2["properties_grid"]["lat"].values,
    sic_analysis=exp2["properties_grid"]["properties"],
    output_path=folder_plot,
    fig_name="fig2_seaice_prop2_exp2_monthly_mean_selected_months_Arctic.png",
    experiment="Exp2",
    variable_type="property",
    property_index=1,
    property_name="Sea ice property 2 (grid space)",
    plot_type="mean",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_diff = plot_monthly_mean_sic(
    lon_analysis=exp2["properties_grid"]["lon"].values,
    lat_analysis=exp2["properties_grid"]["lat"].values,
    sic_analysis=exp2["properties_grid"]["properties"],
    sic_reference=exp1["properties_grid"]["properties"],
    output_path=folder_plot,
    fig_name="fig3_seaice_prop2_difference_exp2_minus_exp1.png",
    experiment="Exp2 - Exp1",
    variable_type="property",
    property_index=1,
    property_name="Sea ice property 2 (grid space)",
    plot_type="difference",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

#South hemisphere
fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp1["properties_grid"]["lon"].values,
    lat_analysis=exp1["properties_grid"]["lat"].values,
    sic_analysis=exp1["properties_grid"]["properties"],
    output_path=folder_plot,
    fig_name="fig1_seaice_prop2_exp1_monthly_mean_selected_months_Antarctica.png",
    experiment="Exp1",
    variable_type="property",
    property_index=1,
    property_name="Sea ice property 2 (grid space)",
    plot_type="mean",
    point_lons=None,
    point_lats=None,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp2 = plot_monthly_mean_sic(
    lon_analysis=exp2["properties_grid"]["lon"].values,
    lat_analysis=exp2["properties_grid"]["lat"].values,
    sic_analysis=exp2["properties_grid"]["properties"],
    output_path=folder_plot,
    fig_name="fig2_seaice_prop2_exp2_monthly_mean_selected_months_Antarctica.png",
    experiment="Exp2",
    variable_type="property",
    property_index=1,
    property_name="Sea ice property 2 (grid space)",
    plot_type="mean",
    point_lons=None,
    point_lats=None,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_diff = plot_monthly_mean_sic(
    lon_analysis=exp2["properties_grid"]["lon"].values,
    lat_analysis=exp2["properties_grid"]["lat"].values,
    sic_analysis=exp2["properties_grid"]["properties"],
    sic_reference=exp1["properties_grid"]["properties"],
    output_path=folder_plot,
    fig_name="fig3_seaice_prop2_difference_exp2_minus_exp1_Antarctica.png",
    experiment="Exp2 - Exp1",
    variable_type="property",
    property_index=1,
    property_name="Sea ice property 2 (grid space)",
    plot_type="difference",
    point_lons=None,
    point_lats=None,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

#sea ice prop 3 (obs space)
##NH
fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp1["seaice"]["lon"].values,
    lat_analysis=exp1["seaice"]["lat"].values,
    sic_analysis=exp1["properties_obs"]["properties"],
    output_path=folder_plot,
    fig_name="fig4_seaice_prop3_exp1_monthly_mean_selected_months_Arctic.png",
    experiment="Exp1",
    plot_type="mean",
    variable_type="property_obs",
    property_name="Sea ice property 3 (obs space)",
    tbobs=exp1["tbobs"],
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["properties_obs"]["properties"],
    output_path=folder_plot,
    fig_name="fig4_seaice_prop3_exp2_monthly_mean_selected_months_Arctic.png",
    experiment="Exp2",
    plot_type="mean",
    variable_type="property_obs",
    property_name="Sea ice property 3 (obs space)",
    tbobs=exp2["tbobs"],
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_diff = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["properties_obs"]["properties"],
    sic_reference=exp1["properties_obs"]["properties"],
    output_path=folder_plot,
    fig_name="fig5_seaice_prop3_difference_exp2_minus_exp1_Arctic.png",
    experiment="Exp2 - Exp1",
    variable_type="property_obs",
    property_name="Sea ice property 3 (obs space)",
    plot_type="difference",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="north",
    figsize=(24, 20),
    point_size=14,
    tbobs=exp2["tbobs"],
    tbobs_reference=exp1["tbobs"]
)

##SH
fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp1["seaice"]["lon"].values,
    lat_analysis=exp1["seaice"]["lat"].values,
    sic_analysis=exp1["properties_obs"]["properties"],
    output_path=folder_plot,
    fig_name="fig4_seaice_prop3_exp1_monthly_mean_selected_months_Antartica.png",
    experiment="Exp1",
    plot_type="mean",
    variable_type="property_obs",
    property_name="Sea ice property 3 (obs space)",
    tbobs=exp1["tbobs"],
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_exp1 = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["properties_obs"]["properties"],
    output_path=folder_plot,
    fig_name="fig4_seaice_prop3_exp2_monthly_mean_selected_months_Antartica.png",
    experiment="Exp2",
    plot_type="mean",
    variable_type="property_obs",
    property_name="Sea ice property 3 (obs space)",
    tbobs=exp2["tbobs"],
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14
)

fig, axes, sic_monthly_diff = plot_monthly_mean_sic(
    lon_analysis=exp2["seaice"]["lon"].values,
    lat_analysis=exp2["seaice"]["lat"].values,
    sic_analysis=exp2["properties_obs"]["properties"],
    sic_reference=exp1["properties_obs"]["properties"],
    output_path=folder_plot,
    fig_name="fig5_seaice_prop3_difference_exp2_minus_exp1_Antarctica.png",
    experiment="Exp2 - Exp1",
    variable_type="property_obs",
    property_name="Sea ice property 3 (obs space)",
    plot_type="difference",
    point_lons=point_lons,
    point_lats=point_lats,
    hemisphere="south",
    figsize=(24, 20),
    point_size=14,
    tbobs=exp2["tbobs"],
    tbobs_reference=exp1["tbobs"]
)

# BT observations
tbobs = exp1["tbobs"]

# sea ice emissivity
emis = exp1["ice_emis"]

#Properties grid space
prop_grid=exp1['properties_grid']

#Properties obs space
prop_obs = exp1['properties_obs']

# index of fixed grid associated to each satellite observation
igrid_obs = tbobs["igrid"].values

# sea ice concentration
sic = exp1["seaice"]["seaice"]

lagsteps = exp1["seaice"]["lagstep"].values

# lagstep 0 = 1 April 2024
reference_date = pd.Timestamp("2024-04-01")

lagstep_dates = reference_date + pd.to_timedelta(lagsteps, unit="D")

emis_points = {}
prop_obs_points = {}
scanpos_points={}
zenith_points={}

for key, p in points.items():

    # index of the cell we want to save
    grid_idx = p["igrid"]

    # True it it belongs to that cell
    mask = igrid_obs == grid_idx

    # Select all the observations
    emis_selected = emis.isel(iobs=mask)
    prop_obs_selected= prop_obs.isel(iobs=mask)
    scanpos_selected = scanpos_all.isel(iobs=mask)
    zenith_selected = zenith_adjusted.isel(iobs=mask)
    # save results
    emis_points[key] = emis_selected
    scanpos_points[key] = scanpos_selected
    zenith_points[key]= zenith_selected
    prop_obs_points[key]=prop_obs_selected
    print(f"\n{p['title']}")
    print(f"igrid: {grid_idx}")
    print(f"Number of observations: {emis_selected.sizes['iobs']}")


seasonal_emis = {}
seasonal_zenith = {}
seasonal_scanpos = {}
seasonal_prop_obs = {}

for key, ds in emis_points.items():
    dates = ds["date_time_fromjd"]
    months = dates.dt.month

    winter_mask = months.isin([12, 1, 2])
    summer_mask = months.isin([6, 7, 8])

    seasonal_emis[key] = {
        "winter": ds.isel(iobs=winter_mask),
        "summer": ds.isel(iobs=summer_mask)
    }
    seasonal_prop_obs[key] = {
        "winter": {
                "date": dates[winter_mask],
                "prop_obs":prop_obs_points[key].isel(iobs=winter_mask)
            },
        "summer": {
                "date": dates[summer_mask],
                "prop_obs":prop_obs_points[key].isel(iobs=summer_mask)
            }
    }
    seasonal_zenith[key] = {
        "winter": {
                "date":dates[winter_mask],
                "zenith":zenith_points[key].isel(iobs=winter_mask)
            },
        "summer": {
                "date": dates[summer_mask],
                "zenith": zenith_points[key].isel(iobs=summer_mask)
        }
    }

    seasonal_scanpos[key] = {
        "winter":  {
                "date": dates[winter_mask],
                "scanpos":scanpos_points[key].isel(iobs=winter_mask),
        },
        "summer": {
                "date":dates[summer_mask],
                "scanpos":scanpos_points[key].isel(iobs=summer_mask)
        }
    }

    print(f"\n{key}")
    print("Winter observations:",
          seasonal_emis[key]["winter"].sizes["iobs"])
    print("Summer observations:",
          seasonal_emis[key]["summer"].sizes["iobs"])


sic_seasonal = {}
siprop1_seasonal = {}
siprop2_seasonal = {}
for key, p in points.items():

    sic_seasonal[key] = {}
    siprop1_seasonal[key] = {}
    siprop2_seasonal[key] = {}

    # SIC time series for the selected grid cell
    sic_series = sic.sel(grid=p["igrid"])

    # sea ice properties for the selected grid cell
    siprop_series= prop_grid.properties.sel(grid=p["igrid"])

    for season in ["winter", "summer"]:

        ds = seasonal_emis[key][season]

        emis_days = pd.to_datetime(
            ds["date_time_fromjd"].values
        ).normalize()

        indices = lagstep_dates.normalize().get_indexer(emis_days)

        if np.any(indices == -1):
            raise ValueError("Some emissivity dates do not match SIC dates")

        sic_values = sic_series.values[indices]
        siprop1_values=siprop_series.sel(prop=0).values[indices]
        siprop2_values=siprop_series.sel(prop=1).values[indices]

        # Store SIC and dates together
        sic_seasonal[key][season] = xr.DataArray(
            sic_values,
            dims=["iobs"],
            coords={
                "date": ("iobs", emis_days)
            },
            name="sic"
        )
        # Store sea ice property 1 grid and dates together
        siprop1_seasonal[key][season] = xr.DataArray(
            siprop1_values,
            dims=["iobs"],
            coords={
                "date": ("iobs", emis_days)
            },
            name="siprop1"
        )
        # Store sea ice property 2 grid and dates together
        siprop2_seasonal[key][season] = xr.DataArray(
            siprop2_values,
            dims=["iobs"],
            coords={
                "date": ("iobs", emis_days)
            },
            name="siprop2"
        )

        print(
            f"{key} - {season}: "
            f"mean SIC = {np.nanmean(sic_values):.3f}"
        )


plot_seasonal_emissivity(
    seasonal_emis=seasonal_emis,
    points=points,
    folder_plot=folder_plot,
    season="winter",
    experiment="Exp1",
    filename="Winter_sea_ice_emissivity_MYI_FYI.png"
)

plot_seasonal_sic(
    sic_seasonal=sic_seasonal,
    points=points,
    folder_plot=folder_plot,
    season="winter",
    experiment="Exp1",
    filename="Winter_sea_ice_concentration_FYI_MYI.png"
)


# ==========================================
# GENERAL CONFIGURATION
# ==========================================

channel_labels = ["23V", "31V", "50V", "53V", "89V"]

channels = np.arange(len(channel_labels))

season_markers = {
    "winter": "o",
    "summer": "^"
}

# ==========================================
# 1. CALCULATE SUMMARY DATA
# ==========================================

summary_data = calculate_summary_data(
    seasonal_emis=seasonal_emis,
    seasonal_zenith=seasonal_zenith,
    seasonal_scanpos=seasonal_scanpos,
    zenith_adjusted=zenith_adjusted,
    scanpos_all=scanpos_all,
    channel_labels=channel_labels
)

# ==========================================
# 2. GENERATE SUMMARY FIGURE
# ==========================================

plot_summary_figure(
    calculated_data=summary_data,
    points=points,
    sic_seasonal=sic_seasonal,
    siprop1_seasonal=siprop1_seasonal,
    siprop2_seasonal=siprop2_seasonal,
    seasonal_prop_obs=seasonal_prop_obs,
    seasonal_emis=seasonal_emis,
    folder_plot=folder_plot,
    channel_labels=channel_labels,
    season_markers=season_markers,
    experiment="Exp1",
    filename="Sea_ice_properties_MYI_FYI.png",
    dpi=300
)








emis = exp2["ice_emis"]["ice_emis"]
tbobs = exp2["tbobs"]
seaice = exp2["seaice"]["seaice"]
reference_date = pd.Timestamp("2024-04-01")

lagsteps = seaice["lagstep"].values
lagstep_dates = (
    reference_date + pd.to_timedelta(lagsteps, unit="D")
)
seaice = seaice.assign_coords(
    date=("lagstep", lagstep_dates.normalize())
)
# Replace the lagstep index with a date index
seaice = seaice.swap_dims({"lagstep": "date"})

# Match the daily SIC to each observation using igrid and istep
sic_obs = seaice.sel(
    grid=tbobs["igrid"],
    date=tbobs["date_time_fromjd"].dt.floor("D")
)

# ==========================================
# GENERAL CONFIGURATION
# ==========================================

season = "summer"  # "winter" or "summer"

season_months = {
    "winter": [12, 1, 2],
    "summer": [6, 7, 8]
}

season_title = season.capitalize()

# SIC threshold
sic_threshold = 0.7

# Channel
channel = 2
channel_labels = ["23V", "31V", "50V", "53V", "89V"]
####################################################



# Select observations belonging to the chosen season
months = tbobs["date_time_fromjd"].dt.month
season_mask = months.isin(season_months[season])

# Select observations with SIC above the threshold
sic_mask = sic_obs > sic_threshold

# Combine both conditions
valid_mask = season_mask & sic_mask

# Select channel and valid observations
emis_season = emis.isel(
    iobs=valid_mask,
    channel=channel
)

igrid_season = tbobs["igrid"].isel(iobs=valid_mask)
zenith_season = zenith_adjusted.isel(iobs=valid_mask)
scanpos_season = scanpos_all.isel(iobs=valid_mask)

lat_season = tbobs["lat"].isel(iobs=valid_mask)
lon_season = tbobs["lon"].isel(iobs=valid_mask)

emis_by_zenith = {}

for zenith_level in zenith_levels:

    # Select observations belonging to this zenith level
    mask = zenith_season == zenith_level

    # Create a DataFrame with the selected observations
    df = pd.DataFrame({
        "igrid": igrid_season.values[mask.values],
        "lat": lat_season.values[mask.values],
        "lon": lon_season.values[mask.values],
        "emis": emis_season.values[mask.values]
    })

    # Calculate mean emissivity for each grid cell
    df_mean = (
        df.groupby("igrid", as_index=False)
        .agg(
            emis=("emis", "mean"),
            n_obs=("emis", "count"),
            lat=("lat", "first"),
            lon=("lon", "first")
        )
    )

    emis_by_zenith[zenith_level] = df_mean

emis_by_scanpos = {}

for scan_pos_val in mean_zenith_scanpos.scanpos.values:

    # Select observations belonging to this zenith level
    mask = scanpos_season == scan_pos_val

    # Create a DataFrame with the selected observations
    df = pd.DataFrame({
        "igrid": igrid_season.values[mask.values],
        "lat": lat_season.values[mask.values],
        "lon": lon_season.values[mask.values],
        "emis": emis_season.values[mask.values]
    })

    # Calculate mean emissivity for each grid cell
    df_mean = (
        df.groupby("igrid", as_index=False)
        .agg(
            emis=("emis", "mean"),
            n_obs=("emis", "count"),
            lat=("lat", "first"),
            lon=("lon", "first")
        )
    )

    emis_by_scanpos[scan_pos_val] = df_mean





#####Plots#####
####Plots emissivity by zenith
##NH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_zenith,
    levels=zenith_levels,
    output_path=folder_plot,
    filename=(
        f"{season}_emissivity_zenith_maps_"
        f"exp2_NH_SIC_above_{sic_threshold}_"
        f"ch{channel_labels[channel]}.png"
    ),
    level_type="zenith",
    plot_type="emissivity",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="north",
    season=season,
    point_size=5
)
##SH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_zenith,
    levels=zenith_levels,
    output_path=folder_plot,
    filename=(
        f"{season}_emissivity_zenith_maps_"
        f"exp2_SH_SIC_above_{sic_threshold}_"
        f"ch{channel_labels[channel]}.png"
    ),
    level_type="zenith",
    plot_type="emissivity",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="south",
    season=season,
    point_size=5
)
####Plots nb obs by zenith
##NH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_zenith,
    levels=zenith_levels,
    output_path=folder_plot,
    filename=f"{season}_observation_counts_zenith_maps_exp2_NH_SIC_above_{sic_threshold}_ch{channel_labels[channel]}.png",
    level_type="zenith",
    plot_type="counts",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="north",
    season=season,
    point_size=5
)
##SH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_zenith,
    levels=zenith_levels,
    output_path=folder_plot,
    filename=f"{season}_observation_counts_zenith_maps_exp2_SH_SIC_above_{sic_threshold}_ch{channel_labels[channel]}.png",
    level_type="zenith",
    plot_type="counts",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="south",
    season=season,
    point_size=5
)


####Plots emissivity by scan position
scanpos_levels = mean_zenith_scanpos.scanpos.values
##NH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_scanpos,
    levels=scanpos_levels,
    output_path=folder_plot,
    filename=f"{season}_emissivity_scanpos_maps_exp2_NH_SIC_above_{sic_threshold}_ch{channel_labels[channel]}.png",
    level_type="scanpos",
    plot_type="emissivity",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="north",
    season=season,
    point_size=5
)
##SH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_scanpos,
    levels=scanpos_levels,
    output_path=folder_plot,
    filename=f"{season}_emissivity_scanpos_maps_exp2_SH_SIC_above_{sic_threshold}_ch{channel_labels[channel]}.png",
    level_type="scanpos",
    plot_type="emissivity",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="south",
    season=season,
    point_size=5
)

####Plots nb obs by scan position
##NH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_scanpos,
    levels=scanpos_levels,
    output_path=folder_plot,
    filename=f"{season}_observation_counts_scanpos_maps_exp2_NH_SIC_above_{sic_threshold}_ch{channel_labels[channel]}.png",
    level_type="scanpos",
    plot_type="counts",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="north",
    season=season,
    point_size=5
)
##SH
fig, axes = plot_emis_level_maps(
    emis_by_level=emis_by_scanpos,
    levels=scanpos_levels,
    output_path=folder_plot,
    filename=f"{season}_observation_counts_scanpos_maps_exp2_SH_SIC_above_{sic_threshold}_ch{channel_labels[channel]}.png",
    level_type="scanpos",
    plot_type="counts",
    experiment="Exp2",
    channel_frequency=channel_labels[channel],
    hemisphere="south",
    season=season,
    point_size=5
)











# First and last zenith reference levels
zenith_first = zenith_levels[0]
zenith_last = zenith_levels[-1]

# Extract emissivity data
df_first = emis_by_zenith[zenith_first][
    ["igrid", "lat", "lon", "emis"]
].rename(columns={"emis": "emis_first"})

df_last = emis_by_zenith[zenith_last][
    ["igrid", "emis"]
].rename(columns={"emis": "emis_last"})

# Match grid cells and calculate emissivity difference
df_difference = df_first.merge(
    df_last,
    on="igrid",
    how="inner"
)

df_difference["delta_emis"] = (
    df_difference["emis_last"] - df_difference["emis_first"]
)

print(f"First zenith level: {zenith_first:.2f}°")
print(f"Last zenith level: {zenith_last:.2f}°")
print(f"Number of grid cells: {len(df_difference)}")
print(f"Mean emissivity difference: {df_difference['delta_emis'].mean():.5f}")





def plot_emis_zenith_difference(
    df_difference,
    output_path,
    filename,
    experiment="Exp1",
    channel_frequency="23V",
    hemisphere="north",
    season="winter",
    lat_lims=None,
    figsize=(12, 12),
    point_size=25,
    cmap="RdBu_r"
):

    # Select hemisphere
    hemisphere = hemisphere.lower()

    if hemisphere == "north":
        projection = ccrs.NorthPolarStereo()
        if lat_lims is None:
            lat_lims = (50, 90)
        region_name = "Arctic"

    elif hemisphere == "south":
        projection = ccrs.SouthPolarStereo()
        if lat_lims is None:
            lat_lims = (-90, -50)
        region_name = "Antarctic"

    else:
        raise ValueError("hemisphere must be 'north' or 'south'")

    # Symmetric colour limits around zero
    max_abs = np.nanmax(np.abs(df_difference["delta_emis"]))

    norm = TwoSlopeNorm(
        vmin=-max_abs,
        vcenter=0,
        vmax=max_abs
    )

    # Create figure
    fig, ax = plt.subplots(
        figsize=figsize,
        subplot_kw={"projection": projection}
    )

    ax.set_extent(
        [-180, 180, lat_lims[0], lat_lims[1]],
        crs=ccrs.PlateCarree()
    )

    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.LAND, facecolor="gray")
    ax.add_feature(
        cfeature.OCEAN,
        facecolor=(0.7, 0.75, 0.8)
    )

    ax.gridlines(linewidth=0.5, alpha=0.5)

    # Plot emissivity difference
    sc = ax.scatter(
        df_difference["lon"],
        df_difference["lat"],
        c=df_difference["delta_emis"],
        s=point_size,
        cmap=cmap,
        norm=norm,
        transform=ccrs.PlateCarree()
    )

    # Colourbar
    cbar = fig.colorbar(
        sc,
        ax=ax,
        orientation="horizontal",
        fraction=0.045,
        pad=0.06
    )

    cbar.set_label(
        r"$\Delta$ Mean Sea-Ice Emissivity",
        fontsize=15
    )

    cbar.ax.tick_params(labelsize=12)

    # Title
    fig.suptitle(
        f"{experiment} – {region_name} {season.capitalize()} "
        f"Emissivity Difference ({channel_frequency})\n"
        f"Zenith: {zenith_first:.2f}° to {zenith_last:.2f}°",
        fontsize=18,
        fontweight="bold"
    )

    fig.savefig(
        f"{output_path}/{filename}",
        dpi=300,
        bbox_inches="tight"
    )

    return fig, ax


from matplotlib.colors import TwoSlopeNorm
fig, ax = plot_emis_zenith_difference(
    df_difference=df_difference,
    output_path=folder_plot,
    filename=f"{season}_emissivity_difference_zenith_exp1_NH_ch{channel_labels[channel]}.png",
    experiment="Exp1",
    channel_frequency=channel_labels[channel],
    hemisphere="north",
    season=season
)



tb = exp1["ice_emis"]   # alias corto
letters = iter(ascii_lowercase)

# -----------------------------
# Crear figura
# -----------------------------
fig = plt.figure(figsize=(12, 10))

# =============================
# a) MAPA (fila superior)
# =============================
ax_map = plt.subplot2grid((2, 4), (0, 1), colspan=2,
                          projection=ccrs.NorthPolarStereo())

polarCentral_set_latlim([50, 90], ax_map)

ax_map.add_feature(cfeature.COASTLINE)
ax_map.add_feature(cfeature.LAND, facecolor="gray")
ax_map.add_feature(cfeature.OCEAN, facecolor=(0.7, 0.75, 0.8))
ax_map.gridlines()

for p in points.values():
    lon_pt, lat_pt = p["coord"]
    ax_map.plot(
        lon_pt, lat_pt, "o",
        color=p["color"],
        markersize=8,
        transform=ccrs.PlateCarree()
    )

ax_map.set_title("Study points in the Arctic", fontsize=22)
ax_map.text(-0.18, 1.02, "a)",
            transform=ax_map.transAxes,
            fontsize=22)

# =============================
# b) y c) EMISIVIDAD vs CANAL
# =============================

# Filtrar observaciones del día
mask = tb.date_time_fromjd.dt.floor("D") == target_date
indices = np.where(mask)[0]

# Subplots normales (NO Cartopy)
ax_b = plt.subplot2grid((2, 4), (1, 0), colspan=2)
ax_c = plt.subplot2grid((2, 4), (1, 2), colspan=2)

for ax, key, label in zip(
        [ax_b, ax_c],
        points.keys(),
        ["b)", "c)"]):

    lon_pt, lat_pt = points[key]["coord"]
    color = points[key]["color"]

    # Distancia al punto (usar .values para evitar problemas con xarray)
    dist2 = (
        (tb.lon.isel(iobs=indices).values - lon_pt) ** 2 +
        (tb.lat.isel(iobs=indices).values - lat_pt) ** 2
    )

    iobs = indices[np.argmin(dist2)]
    values = tb.ice_emis.isel(iobs=iobs).values

    ax.plot(
        np.arange(1, values.size + 1),
        values,
        "o-",
        color=color
    )

    ax.set_xticks(np.arange(1, values.size + 1))
    ax.set_xticklabels(channel_labels, fontsize=22)

    ax.set_ylim(0.8, 1)
    ax.set_xlabel("Channel", fontsize=22)
    ax.set_ylabel("Sea-ice emissivity", fontsize=22)

    ax.tick_params(axis='x', labelsize=18)
    ax.tick_params(axis='y', labelsize=18, right=True)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    # Minor ticks en Y
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))  # 1 minor tick entre majors

    # Apariencia de los ticks
    ax.tick_params(axis='y', which='minor', length=2, right=True)
    ax.tick_params(axis='y', which='major', length=5)

    ax.set_title(points[key]["title"], fontsize=22)

    ax.text(0.03, 1.015, label,
            transform=ax.transAxes,
            fontsize=22)

# -----------------------------
# Ajuste final
# -----------------------------
plt.tight_layout()
plt.subplots_adjust(wspace=0.99)
plt.show()
fig.savefig(
    f"{folder}/ice_emis_points_channels_{day_label}.png",
    dpi=300,
    bbox_inches="tight"
)




