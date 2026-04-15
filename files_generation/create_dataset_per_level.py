import numpy as np
import xarray as xr
import os
import glob
import sys
import dask

APPLY_LOG_TO_OUTPUTS = False
STATS_MODE = "per_level"   # options: "global", "per_level"

# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def get_reduce_dims(var, mode):
    if mode == "global":
        if "lev" in var.dims:
            return ("time", "lev", "ncol")
        elif "time" in var.dims:
            return ("time", "ncol")
        else:
            return ("ncol",)

    elif mode == "per_level":
        if "lev" in var.dims:
            return ("time", "ncol")  # <-- keep lev!
        elif "time" in var.dims:
            return ("time", "ncol")
        else:
            return ("ncol",)

def apply_standardization(var, mean, std):
    std_safe = xr.where(std < 1e-14, 1.0, std)
    return (var - mean) / std_safe

def prepare_3d(var):
    return var.transpose("time", "lev", "ncol")

def prepare_2d(var):
    var = var.expand_dims(lev=[0])
    return var.transpose("time", "lev", "ncol")

def prepare_1d(var,time_dim):
    var = var.expand_dims(lev=[0])
    var = var.expand_dims(time=time_dim)
    return var.transpose("time", "lev", "ncol")

# --------------------------------------------------
# Signed log transform
# --------------------------------------------------

EPSILON = 1e-8 

def signed_log_transform(var, eps=EPSILON):
    return xr.apply_ufunc(
        lambda x: np.sign(x) * np.log1p(np.abs(x) / eps),
        var,
        dask="parallelized",
        output_dtypes=[var.dtype],
    )

# --------------------------------------------------
# Input and Output Variables
# --------------------------------------------------

file_dir = "/pscratch/sd/s/scalandr/test2/training_1month.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run/"
output_dir = "/pscratch/sd/s/scalandr/training/files_generation/files_per_level/"
os.makedirs(output_dir, exist_ok=True)

# 3D inputs (time, lev, ncol)
feature_3d_vars = [
    "GW_STATE_Zm", "GW_STATE_V", "GW_STATE_U", 
    "GW_STATE_T", "GW_STATE_S", "GW_STATE_Q_VAP",
    "GW_STATE_Q_LIQ", "GW_STATE_Q_ICE",
    "FRONTGFA", "FRONTGF", "NETDT"
]

# 2D inputs (time, ncol)
feature_2d_vars = [
    "SGH",
    "GW_STATE_PS",
    "GW_STATE_PHIS"
]

# 1D inputs (ncol)
feature_1d_vars = [
    "lat",
    "lon"
]

# Outputs (time, lev, ncol)
output_vars = [
    "FRT_TEND_U", "FRT_TEND_V", "FRT_TEND_T",
#    "FRT_TEND_Q_VAP", "FRT_TEND_Q_LIQ", "FRT_TEND_Q_ICE",
    "CNV_TEND_U", "CNV_TEND_V", "CNV_TEND_T",
#    "CNV_TEND_Q_VAP", "CNV_TEND_Q_LIQ", "CNV_TEND_Q_ICE",
    "ORO_TEND_U", "ORO_TEND_V", "ORO_TEND_T"
#    "ORO_TEND_Q_VAP", "ORO_TEND_Q_LIQ", "ORO_TEND_Q_ICE"
]

all_vars = feature_3d_vars + feature_2d_vars + output_vars

# --------------------------------------------------
# Gather files
# --------------------------------------------------

pattern = os.path.join(
    file_dir,
    "training_1month.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.2012-01-*.nc"
)

daily_files = sorted(glob.glob(pattern))
print(f"Found {len(daily_files)} January files")

# --------------------------------------------------
# Compute GLOBAL statistics
# --------------------------------------------------

print("\nCreating global dataset...\n")

ds_all = xr.open_mfdataset(
    daily_files,
    combine="nested",
    concat_dim="time",
    chunks={"ncol": 3600}, #{"time": 48},
    data_vars=all_vars,
)

#ds_all = ds_all.persist()
#print(ds_all)

print("\nOutput log transform:", APPLY_LOG_TO_OUTPUTS, "\n")

print("\nBuilding reduction graph...\n")

means = {}
stds = {}

for name in all_vars:
    var = ds_all[name]

    # apply log transform only for outputs if enabled
    if APPLY_LOG_TO_OUTPUTS and name in output_vars:
        var = signed_log_transform(var)

    reduce_dims = get_reduce_dims(var, STATS_MODE)

    mean = var.mean(dim=reduce_dims)
    #std = var.std(dim=reduce_dims)
    mean_sq = (var**2).mean(dim=reduce_dims)
    std = (mean_sq - mean**2) ** 0.5

    means[name] = mean
    stds[name] = std

print("\nTriggering global computation...\n")

mean_results, std_results = dask.compute(
    list(means.values()),
    list(stds.values())
)

print("\nGlobal statistics computed.\n")

stats = {}

for i, name in enumerate(all_vars):
    mean_val = mean_results[i]
    std_val  = std_results[i]
    stats[name] = (mean_val, std_val)

    print(f"{name}:")
    print("  mean dims:", getattr(mean_val, "dims", "scalar"))
    print("  std dims :", getattr(std_val, "dims", "scalar"))

ds_all.close()

# --------------------------------------------------
# Process each daily file using fixed stats
# --------------------------------------------------

for file_path in daily_files:

    print(f"Processing {file_path}")
    ds = xr.open_dataset(file_path, chunks={"time": 48})

    # ------------------ FEATURES ------------------

    feature_vars = []

    # 3D
    for name in feature_3d_vars:
        mean, std = stats[name]
        var = apply_standardization(ds[name], mean, std)
        feature_vars.append(prepare_3d(var))

    # 2D
    for name in feature_2d_vars:
        mean, std = stats[name]
        var = apply_standardization(ds[name], mean, std)
        feature_vars.append(prepare_2d(var))

    # 1D
#    for name in feature_1d_vars:
#        mean, std = stats[name]
#        var = apply_standardization(ds[name], mean, std)
#        feature_vars.append(prepare_1d(var, ds.time))

    features_lev = xr.concat(feature_vars, dim="lev",
                             coords="minimal", compat="override")

    features = features_lev.rename({"lev": "idim"}) \
                           .transpose("time", "idim", "ncol")

    features = features.assign_coords(
        idim=np.arange(features.sizes["idim"])
    )

    # ------------------ OUTPUTS ------------------

    output_vars_list = []

    for name in output_vars:
        var = ds[name]
        if APPLY_LOG_TO_OUTPUTS:
            var = signed_log_transform(var)
        mean, std = stats[name]
        var = apply_standardization(var, mean, std)
        output_vars_list.append(prepare_3d(var))

    output_lev = xr.concat(output_vars_list, dim="lev",
                           coords="minimal", compat="override")

    output = output_lev.rename({"lev": "odim"}) \
                       .transpose("time", "odim", "ncol")

    output = output.assign_coords(
        odim=np.arange(output.sizes["odim"])
    )

    # ------------ STATS DATASET ----------------

    stat_vars = {}

    for name in all_vars:
        mean, std = stats[name]

        if STATS_MODE == "global":
            stat_vars[f"{name}_mean"] = xr.DataArray(mean)
            stat_vars[f"{name}_std"]  = xr.DataArray(std)

        elif STATS_MODE == "per_level":
            if "lev" in mean.dims:
                stat_vars[f"{name}_mean"] = mean.rename({"lev": "stat_lev"})
                stat_vars[f"{name}_std"]  = std.rename({"lev": "stat_lev"})
            else:
                stat_vars[f"{name}_mean"] = xr.DataArray(mean)
                stat_vars[f"{name}_std"]  = xr.DataArray(std)

    # ------------------ SAVE ------------------

    base_name = os.path.basename(file_path)
    date_part = base_name.split(".")[-2]
    date_str = date_part[:10]

    dataset_name = (
        f"ml_training_dataset_"
        f"F20TR.ne30pg2_r05_IcoswISC30E3r5_"
        f"{date_str}.nc"
    )

    new_ds = xr.Dataset(
        {
            "features": features,
            "output": output,
            "lat": ds["lat"],
            "lon": ds["lon"],
            **stat_vars,
        },
        coords={
            "time": ds.time,
            "ncol": ds.ncol,
        }
    )

    new_ds.attrs["stats_mode"] = str(STATS_MODE)
    new_ds.attrs["log_transform"] = str(APPLY_LOG_TO_OUTPUTS)

    new_ds.to_netcdf(
        os.path.join(output_dir, dataset_name),
        unlimited_dims="time"
    )

    print(f"Saved {dataset_name}")
    ds.close()
