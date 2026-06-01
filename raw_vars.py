# Plot raw vars distributions

import sys
import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
Month = False
if Month:
    data_dir = Path("/pscratch/sd/s/scalandr/test2/training_1month.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run")
    start_date = datetime(2012, 1, 1)
    ndays = 21
else:
    data_dir = Path("/pscratch/sd/s/scalandr/test2/training_4years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run")

var_names = [
    "FRT_TEND_U", "FRT_TEND_V", "FRT_TEND_T",
    "CNV_TEND_U", "CNV_TEND_V", "CNV_TEND_T",
    "ORO_TEND_U", "ORO_TEND_V", "ORO_TEND_T"
]

# -------------------------------------------------
# BUILD FILE LIST (21 days)
# -------------------------------------------------
files = []

if Month:
    for i in range(ndays):
        date = start_date + timedelta(days=i)
        fname = (
            f"training_1month.FcaseControl101."
            f"F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1."
            f"{date.strftime('%Y-%m-%d')}-00000.nc"
        )
        files.append(data_dir / fname)
else:
    pattern = os.path.join(data_dir, "training_4years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.*.nc")

    for filepath in sorted(glob.glob(pattern)):
        filename = os.path.basename(filepath)

        # extract year from filename
        # format: ..._YYYY-MM-DD-XXXXX.nc
        date_part = filename.split("eam.h1.")[-1].replace(".nc", "")
        year = int(date_part.split("-")[0])

        if year in [2012, 2013, 2014]:
            files.append(filepath)

print("Using files:")
for f in files:
    print(f)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
print("\nLoading data...")
ds = xr.open_mfdataset(files, combine="by_coords")

# -------------------------------------------------
# EXTRACT + FLATTEN
# -------------------------------------------------
lev_zero_fraction = np.zeros((9,80))
j = 0
pdf_data = {}

for var in var_names:
    arr = ds[var].values  # (time, lev, ncol)
    flat = arr.reshape(-1)
    abs_nonzero = np.abs(flat[flat != 0])
    pdf_data[var] = abs_nonzero

    total = flat.size

    # -------------------------------------------------
    # 1. exact zeros
    # -------------------------------------------------

    exact_zero_mask = flat == 0.0
    n_exact_zero = np.sum(exact_zero_mask)
    pct_exact_zero = 100 * n_exact_zero / total

    # -------------------------------------------------
    # 2. where zeros occur (per level)
    # -------------------------------------------------

    lev_zero_count = np.sum(arr == 0.0, axis=(0,2))   # (lev)
    lev_total = arr.shape[0] * arr.shape[2]

    lev_zero_fraction[j,:] = lev_zero_count / lev_total
    j = j+1

    # -------------------------------------------------
    # 3. near zeros
    # -------------------------------------------------

    near_zero_mask = (np.abs(flat) < 1e-12) & (flat != 0)
    n_near_zero = np.sum(near_zero_mask)
    pct_near_zero = 100 * n_near_zero / total

    # -------------------------------------------------
    # 4. non-zero values
    # -------------------------------------------------

    nonzero_mask = np.abs(flat) >= 1e-12
    n_nonzero = np.sum(nonzero_mask)
    pct_nonzero = 100 * n_nonzero / total

    # -------------------------------------------------
    # 5. magnitude ranges
    # -------------------------------------------------

    abs_vals = np.abs(flat)

    range1 = np.sum((abs_vals >= 1e-12) & (abs_vals < 1e-8))
    range2 = np.sum((abs_vals >= 1e-8) & (abs_vals < 1e-4))
    range3 = np.sum((abs_vals >= 1e-4) & (abs_vals < 1e-1))
    pct_range1 = 100 * range1 / total
    pct_range2 = 100 * range2 / total
    pct_range3 = 100 * range3 / total

    print(f"\n{var}")
    print(f"Total samples: {total}")

    print(f"Exact zeros: {n_exact_zero} ({pct_exact_zero:.3f} %)")

    print(f"Near zeros (<1e-12): {n_near_zero} ({pct_near_zero:.3f} %)")

    print(f"Non-zero (>=1e-12): {n_nonzero} ({pct_nonzero:.3f} %)")

    print("Ranges among non-zero:")
    print(f"[1e-12,1e-8): {range1} ({pct_range1:.3f} %)")
    print(f"[1e-8,1e-4): {range2} ({pct_range2:.3f} %)")
    print(f"[1e-4,1e-1): {range3} ({pct_range3:.3f} %)")

    # -------------------------------------------------
    # 6. Levels that are entirely zero (across all time and columns)
    # -------------------------------------------------

    # shape: (lev,)
    lev_all_zero = np.all(arr == 0.0, axis=(0, 2))

    zero_levels = np.where(lev_all_zero)[0]

    print(f"Levels that are entirely zero: {zero_levels}")
    print(f"Number of fully-zero levels: {len(zero_levels)}")

    # -------------------------------------------------
    # 7. Columns that are entirely zero (across all time and levels)
    # -------------------------------------------------

    # shape: (ncol,)
    col_all_zero = np.all(arr == 0.0, axis=(0, 1))

    zero_columns = np.where(col_all_zero)[0]

    print(f"Columns that are entirely zero: {zero_columns}")
    print(f"Number of fully-zero columns: {len(zero_columns)}")

sys.exit()

# -------------------------------------------------
# PLOTTING
# -------------------------------------------------
fig, axes = plt.subplots(3, 3, figsize=(20, 12))
axes = axes.flatten()

for i, var in enumerate(var_names):
    axes[i].plot(lev_zero_fraction[i,:])
    axes[i].set_xlabel("Model level")
    axes[i].set_ylabel("Fraction of exact zeros")
    axes[i].set_title(var)
    axes[i].grid()
plt.tight_layout()
plt.savefig(f"eval/4years/zero_profile.png")
plt.close()

fig, axes = plt.subplots(3, 3, figsize=(20, 12))
axes = axes.flatten()

for i, var in enumerate(var_names):
    vals = pdf_data[var]
    # log-spaced bins
    bins = np.logspace(
        np.log10(vals.min()),
        np.log10(vals.max()),
        100
    )
    axes[i].hist(
        vals,
        bins=bins,
        density=True,
        alpha=0.7
    )
    axes[i].set_xscale("log")
    axes[i].set_yscale("log")
    axes[i].set_title(var)
    axes[i].set_xlabel("|tendency|")
    axes[i].set_ylabel("PDF")
    axes[i].grid()
plt.tight_layout()
plt.savefig("eval/4years/vars_pdf_nonzero_log.png", dpi=200)
plt.close()

fig, axes = plt.subplots(3, 3, figsize=(20, 12))
axes = axes.flatten()

for i, var in enumerate(var_names):
    vals = pdf_data[var]
    axes[i].hist(
        vals,
        bins=100,
        density=True,
        alpha=0.7
    )
    axes[i].set_title(var)
    axes[i].set_xlabel("|tendency|")
    axes[i].set_ylabel("PDF")
    axes[i].grid()
plt.tight_layout()
plt.savefig("eval/4years/vars_pdf_nonzero.png", dpi=200)
plt.close()

print("\nDone.")
