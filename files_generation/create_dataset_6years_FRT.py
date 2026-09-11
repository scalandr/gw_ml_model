import numpy as np
import xarray as xr
import os
import glob
import sys
import dask
from datetime import datetime, timedelta
import cftime

# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def extract_datetime(filepath):
    filename = os.path.basename(filepath)
    time_tag = filename.split(".")[-2] # example: 2015-03-03-21600
    date_str, sec_str = time_tag.rsplit("-", 1)
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    dt = dt + timedelta(seconds=int(sec_str))
    return dt

def get_reduce_dims(var):
    if "lev" in var.dims:
        return ("time", "lev", "ncol")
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

def prepare_1d(var,template):
    # var has dimension ("lev",)
    var = var.expand_dims({
        "time": template.sizes["time"],
        "ncol": template.sizes["ncol"],
    })
    var = var.assign_coords(
        time=template.time,
        ncol=template.ncol
    )
    return var.transpose("time", "lev", "ncol")

# --------------------------------------------------
# Signed log transform for output vars
# --------------------------------------------------

APPLY_LOG_TO_OUTPUTS = True
EPSILON = 1e-10 #1e-8
OUTPUT_STANDARDIZATION = True
MASK_THRESHOLD = 1e-12

if APPLY_LOG_TO_OUTPUTS and not OUTPUT_STANDARDIZATION:
    raise ValueError(
        "Invalid configuration: "
        "APPLY_LOG_TO_OUTPUTS=True requires "
        "OUTPUT_STANDARDIZATION=True"
    )

def signed_log_transform(var, eps=EPSILON):
    return xr.apply_ufunc(
        lambda x: np.sign(x) * np.log1p(np.abs(x) / eps),
        var,
        dask="parallelized",
        output_dtypes=[var.dtype],
    )

def masked_signed_log_standardize(
    var,
    mean=None,
    std=None,
    apply_log=False,
    apply_standardization=False,
    threshold=MASK_THRESHOLD,
):
    mask = np.abs(var) > threshold
    transformed = var
    if apply_log:
        transformed = signed_log_transform(transformed)
    if apply_standardization:
        std_safe = xr.where(std < 1e-14, 1.0, std)
        transformed = (transformed - mean) / std_safe
    out = xr.where(mask, transformed, var)
    return out

# --------------------------------------------------
# Log transform for lev
# --------------------------------------------------

def transform_lev(lev):
    return (np.log10(lev) + 1.0) / 4.0

# --------------------------------------------------
# Input and Output Variables
# --------------------------------------------------

file_dir = "/pscratch/sd/s/scalandr/test2/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run/"
output_dir = "/pscratch/sd/s/scalandr/gw_ml_model/files_generation/files_log_mask/FRT/6years/"
os.makedirs(output_dir, exist_ok=True)

# 3D inputs (time, lev, ncol)
feature_3d_vars = [
    "GW_STATE_Zm", "GW_STATE_V", "GW_STATE_U", 
    "GW_STATE_T", "GW_STATE_S", "GW_STATE_Q_VAP",
    #"GW_STATE_Q_LIQ", "GW_STATE_Q_ICE", "NETDT",
    "FRONTGFA", "FRONTGF"
]

# 2D inputs (time, ncol)
feature_2d_vars = [
    "SGH",
    "GW_STATE_PS",
    "GW_STATE_PHIS"
]

# 1D inputs (lev)
feature_1d_vars = [
    "lev"
]

OUTPUT_GROUPS = {
    "FRT": ["FRT_TEND_U", "FRT_TEND_V", "FRT_TEND_T"],
    "CNV": ["CNV_TEND_U", "CNV_TEND_V", "CNV_TEND_T"],
    "ORO": ["ORO_TEND_U", "ORO_TEND_V", "ORO_TEND_T"],
}

SELECTED_GROUPS = ["FRT"]  #["FTR","CNV","ORO"]

output_vars = [
    var
    for group in SELECTED_GROUPS
    for var in OUTPUT_GROUPS[group]
]

if not output_vars:
    raise ValueError("No output variables selected.")

print("\nSelected output groups:", SELECTED_GROUPS)

if OUTPUT_STANDARDIZATION:
    all_vars = feature_3d_vars + feature_2d_vars + output_vars
else:
    all_vars = feature_3d_vars + feature_2d_vars

# --------------------------------------------------
# Gather files
# --------------------------------------------------

pattern = os.path.join(
    file_dir,
    "training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.20*.nc"
)

data_files = sorted(glob.glob(pattern))
print(f"Found {len(data_files)} files from Jan 1st 2008 to Dec 31st 2013")

train_files = []

for f in data_files:
    dt = extract_datetime(f)

    if dt.year <= 2011:
        train_files.append(f)

print(f"Found {len(train_files)} training files")

# --------------------------------------------------
# Compute GLOBAL statistics from training timesteps
# --------------------------------------------------

print("\nCreating global dataset...\n")

ds_all = xr.open_mfdataset(
    train_files,
    combine="nested",
    concat_dim="time",
    chunks={"ncol": 3600}, #{"time": 48},
    data_vars=all_vars,
)

#ds_all = ds_all.persist()
#print(ds_all)

#train_end = 1095.0
train_end = cftime.DatetimeNoLeap(2012, 1, 1)
ds_all = ds_all.sel(time=ds_all.time < train_end)

t0 = ds_all.time.values[0]
t1 = ds_all.time.values[-1]

print(
    f"\nTraining data spans "
    f"{t0.year:04d}-{t0.month:02d}-{t0.day:02d}"
    f" -> "
    f"{t1.year:04d}-{t1.month:02d}-{t1.day:02d}"
)

print("\nOutput log transform:", APPLY_LOG_TO_OUTPUTS, "\n")

print("\nBuilding reduction graph...\n")

means = {}
stds = {}

for name in all_vars:
    var = ds_all[name]
    reduce_dims = get_reduce_dims(var)

    if name in output_vars:
        mask = np.abs(var) > MASK_THRESHOLD
        transformed = var
        if APPLY_LOG_TO_OUTPUTS:
            transformed = signed_log_transform(transformed)
        transformed_masked = transformed.where(mask)
        mean = transformed_masked.mean(dim=reduce_dims, skipna=True)
        mean_sq = (transformed_masked**2).mean(
            dim=reduce_dims,
            skipna=True
        )
        std = (mean_sq - mean**2) ** 0.5
    else:
        mean = var.mean(dim=reduce_dims)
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
    mean_val = float(mean_results[i])
    std_val  = float(std_results[i])

    print(f"{name}: mean = {mean_val:.6e}, std = {std_val:.6e}")

    stats[name] = (mean_val, std_val)

stats_ds = xr.Dataset()

for name in all_vars:
    stats_ds[f"{name}_mean"] = stats[name][0]
    stats_ds[f"{name}_std"]  = stats[name][1]

stats_file = os.path.join(output_dir, "training_stats.nc")
stats_ds.to_netcdf(stats_file)
print(f"\nSaved statistics to {stats_file}\n")

ds_all.close()

# --------------------------------------------------
# Process each file using fixed stats
# --------------------------------------------------

for file_path in data_files:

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
    for name in feature_1d_vars:
        if name == "lev":
            var = transform_lev(ds[name])
        else:
            var = ds[name]
        var = prepare_1d(var, ds["GW_STATE_U"])
        feature_vars.append(var)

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

        if (not APPLY_LOG_TO_OUTPUTS) and (not OUTPUT_STANDARDIZATION):
            processed = var
        else:
            mean, std = stats[name]
            processed = masked_signed_log_standardize(
                var,
                mean=mean,
                std=std,
                apply_log=APPLY_LOG_TO_OUTPUTS,
                apply_standardization=OUTPUT_STANDARDIZATION,
                threshold=MASK_THRESHOLD
            )

        output_vars_list.append(prepare_3d(processed))

    output_lev = xr.concat(output_vars_list, dim="lev",
                           coords="minimal", compat="override")

    output = output_lev.rename({"lev": "odim"}) \
                       .transpose("time", "odim", "ncol")

    output = output.assign_coords(
        odim=np.arange(output.sizes["odim"])
    )

    # ------------------ SAVE ------------------

    base_name = os.path.basename(file_path)

    # Extract full timestamp string
    time_tag = base_name.split(".")[-2]
    # e.g. "2012-03-04-43200"

    dataset_name = (
        f"ml_training_dataset_"
        f"F20TR.ne30pg2_r05_IcoswISC30E3r5_"
        f"{time_tag}.nc"
    )

    new_ds = xr.Dataset(
        {
            "features": features,
            "output": output,
            "lat": ds["lat"],
            "lon": ds["lon"],
        },
        coords={
            "time": ds.time,
            "ncol": ds.ncol,
        }
    )

    new_ds.to_netcdf(
        os.path.join(output_dir, dataset_name),
        unlimited_dims="time"
    )

    print(f"Saved {dataset_name}")
    ds.close()
