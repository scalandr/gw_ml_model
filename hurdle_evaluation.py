# ============================================================
# HURDLE MODEL EVALUATION
# ============================================================

import os
import sys
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

import torch

sys.path.append("utils/")

from dataloader_definition import Dataset_ANN_CNN
from model_definition import ANN_CNN, ZeroClassifier

# ============================================================
# SETTINGS
# ============================================================

SAVE_DIR = "eval/6years/CNV/hurdle/"
os.makedirs(SAVE_DIR, exist_ok=True)

CLASSIFIER_THRESHOLD = 0.5

NVAR = 3
#VAR_NAMES = ["ORO_TEND_U","ORO_TEND_V","ORO_TEND_T"]
VAR_NAMES = ["CNV_TEND_U","CNV_TEND_V","CNV_TEND_T"]

T_IDX = 0

EPSILON = 1e-10

ACTIVE_THRESHOLD = 1e-12

# ============================================================
# LOAD NORMALIZATION STATS
# ============================================================

# Must match training
stats = {
#    "ORO_TEND_U": {
#        "mean": -1.978525e+00,
#        "std": 8.086098e+00,
#    },
#    "ORO_TEND_V": {
#        "mean": 1.356883e-01,
#        "std": 8.140373e+00,
#    },
#    "ORO_TEND_T": {
#        "mean": 1.016763e+01,
#        "std": 4.080527e+00,
#    },
#    "FRT_TEND_U": {
#        "mean": -1.509259e+00,
#        "std": 1.065852e+01,
#    },
#    "FRT_TEND_V": {
#        "mean": 3.772503e-02,
#        "std": 1.010809e+01,
#    },
#    "FRT_TEND_T": {
#        "mean": 6.529947e+00,
#        "std": 1.269664e+01
#    },
    "CNV_TEND_U": {
        "mean": -3.997489e-01,
        "std": 8.420990e+00,
    },
    "CNV_TEND_V": {
        "mean": -9.888959e-03,
        "std": 7.746169e+00,
    },
    "CNV_TEND_T": {
        "mean": 7.732505e+00,
        "std": 9.305280e+00
    },
}

# ============================================================
# INVERSE TRANSFORM
# ============================================================

def inverse_signed_log_standardization(var, mean, std, eps=EPSILON):
    """
    Undo:
        1) standardization
        2) signed-log transform
    """

    # undo standardization
    var = var * std + mean
    # undo signed-log
    var = np.sign(var) * eps * np.expm1(np.abs(var))

    return var

# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================================================
# CHECKPOINTS
# ============================================================

classifier_ckpt_path = ( "classifier/cls_only/torch_saved_models/6years/CNV/classifier_1x1_global_global_e3sm__train_epoch50.pt")
regressor_ckpt_path = ("torch_saved_models/log_mask/6years/CNV/ann_1x1_global_global_e3sm__train_epoch50.pt")

# ============================================================
# LOAD TEST FILES
# ============================================================

test_files = []

idir = "files_generation/files_log_mask/CNV/"
pattern = os.path.join(idir, "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_*.nc")

for filepath in sorted(glob.glob(pattern)):
    filename = os.path.basename(filepath)
    date_part = filename.split("_")[-1].replace(".nc", "")
    year = int(date_part.split("-")[0])
    if year in [2012, 2013]:
        test_files.append(filepath)

print("Number of test files:", len(test_files))

# ============================================================
# DATASET
# ============================================================

testset = Dataset_ANN_CNN(
    files=test_files,
    domain="global",
    vertical="global",
    stencil=1,
    manual_shuffle=False,
    split="test"
)

testloader = torch.utils.data.DataLoader(
    testset,
    batch_size=1,
    shuffle=False,
    num_workers=4
)

idim = testset.idim
odim = testset.odim
hdim = 4 * idim

nlev = odim // NVAR

print("idim =", idim)
print("odim =", odim)
print("nlev =", nlev)

# ============================================================
# LOAD MODELS
# ============================================================

classifier_ckpt = torch.load(classifier_ckpt_path, map_location="cpu")
regressor_ckpt = torch.load(regressor_ckpt_path, map_location="cpu")

classifier = ZeroClassifier(idim=idim, hdim=hdim, odim=odim, dropout=0.1)
classifier.load_state_dict(classifier_ckpt["model_state_dict"])
classifier.to(device)
classifier.eval()

regressor = ANN_CNN(idim=idim, odim=odim, hdim=hdim, dropout=0.1, stencil=1)
regressor.load_state_dict(regressor_ckpt["model_state_dict"])
regressor.to(device)
regressor.eval()

# ============================================================
# RUN BOTH MODELS
# ============================================================

all_true = []

all_regressor_pred = []

all_classifier_prob = []
all_classifier_pred = []

with torch.no_grad():
    for inp, out in testloader:
        S = inp.shape
        ntime = S[0]
        ncol = S[1]

        inp = inp.reshape(S[0] * S[1], S[2]).float().to(device)
        out = out.reshape(S[0] * S[1], -1).float().to(device)

        # ----------------------------------------
        # classifier
        # ----------------------------------------

        logits = classifier(inp)
        probs = torch.sigmoid(logits)
        pred_binary = (probs > CLASSIFIER_THRESHOLD).float()

        # ----------------------------------------
        # regressor
        # ----------------------------------------

        pred_reg = regressor(inp)

        # ----------------------------------------
        # restore structured shape
        # ----------------------------------------

        out = out.reshape(ntime, ncol, odim)
        pred_reg = pred_reg.reshape(ntime, ncol, odim)
        probs = probs.reshape(ntime, ncol, odim)
        pred_binary = pred_binary.reshape(ntime, ncol, odim)

        all_true.append(out.cpu())
        all_regressor_pred.append(pred_reg.cpu())
        all_classifier_prob.append(probs.cpu())
        all_classifier_pred.append(pred_binary.cpu())

# ============================================================
# CONCATENATE
# ============================================================

y_true = torch.cat(all_true, dim=0).numpy()
y_pred_regressor = torch.cat(all_regressor_pred, dim=0).numpy()
y_pred_binary = torch.cat(all_classifier_pred, dim=0).numpy()

print("y_true shape:", y_true.shape)
print("y_pred_regressor shape:", y_pred_regressor.shape)
print("y_pred_binary shape:", y_pred_binary.shape)
# expected: (ntime, ncol, 240)

#active_true = np.mean(np.abs(y_true) > 1e-12)
#active_pred = np.mean(y_pred_binary)
#print("True active fraction :", active_true)
#print("Pred active fraction :", active_pred)

#false_positive_rate = ((y_pred_binary == 1) & (np.abs(y_true) < 1e-12)).mean()
#false_negative_rate = ((y_pred_binary == 0) & (np.abs(y_true) > 1e-12)).mean()
#print("false_positive_rate:", false_positive_rate)
#print("false_negative_rate:", false_negative_rate)

# ============================================================
# BUILD HURDLE OUTPUT
# ============================================================

y_hurdle = y_pred_regressor.copy()
y_hurdle[y_pred_binary == 0] = 0.0

# ============================================================
# RESHAPE & UN-STANDARDIZE
# ============================================================

y_true = y_true.reshape(y_true.shape[0], y_true.shape[1], NVAR, nlev)
y_hurdle = y_hurdle.reshape(y_hurdle.shape[0], y_hurdle.shape[1], NVAR, nlev)

#for ivar, name in enumerate(VAR_NAMES):
#    vals = y_pred_regressor[:, :, ivar*nlev:(ivar+1)*nlev]

#    print(name)
#    print("mean =", vals.mean())
#    print("std  =", vals.std())
#    print("min  =", vals.min())
#    print("max  =", vals.max())

#y_pred_regressor_trans = y_pred_regressor.copy()
#err = np.abs(y_hurdle[:, :, 0, :])
#idx = np.unravel_index(np.argmax(err), err.shape)
#t, c, lev = idx
#print(
#    y_pred_regressor_trans.reshape(
#        y_pred_regressor_trans.shape[0],
#        y_pred_regressor_trans.shape[1],
#        NVAR,
#        nlev
#    )[t, c, 0, lev]
#)
#u_pred = y_pred_regressor_trans.reshape(
#    y_pred_regressor_trans.shape[0],
#    y_pred_regressor_trans.shape[1],
#    NVAR,
#    nlev
#)[:, :, 0, :]
#print(np.percentile(u_pred, [50, 90, 95, 99, 99.9, 99.99, 99.999]))

y_true_phys = y_true.copy()
y_hurdle_phys = y_hurdle.copy()
for ivar, name in enumerate(VAR_NAMES):
    mean = stats[name]["mean"]
    std  = stats[name]["std"]
    y_true_phys[:, :, ivar, :] = inverse_signed_log_standardization(y_true[:, :, ivar, :], mean, std)
    y_hurdle_phys[:, :, ivar, :] = inverse_signed_log_standardization(y_hurdle[:, :, ivar, :], mean, std)

#for ivar, name in enumerate(VAR_NAMES):
#    truth = y_true_phys[:, :, ivar, :]
#    pred  = y_hurdle_phys[:, :, ivar, :]

#    print("\n", name)
#    print("truth")
#    print(" min =", np.nanmin(truth))
#    print(" max =", np.nanmax(truth))
#    print(" rms =", np.sqrt(np.mean(truth**2)))
#    print("pred")
#    print(" min =", np.nanmin(pred))
#    print(" max =", np.nanmax(pred))
#    print(" rms =", np.sqrt(np.mean(pred**2)))

#    p99 = np.nanpercentile(np.abs(pred), 99)
#    p999 = np.nanpercentile(np.abs(pred), 99.9)

#    print(" pred p99  =", p99)
#    print(" pred p999 =", p999)

#    if name==VAR_NAMES[0]:
#        err = np.abs(y_hurdle_phys[:, :, 0, :])
#        idx = np.unravel_index(np.argmax(err), err.shape)
#        print(idx)
#        print("prediction =", y_hurdle_phys[:, :, 0, :][idx])
#        print("truth      =", y_true_phys[:, :, 0, :][idx])
#        for thresh in [1e-2, 1e-1, 1, 10, 100, 1000]:
#             print(thresh, np.sum(err > thresh))

# ============================================================
# PREDICTED VS. TRUE FIELD — SINGLE TIMESTEP
# ============================================================

grid_file = (
    "/pscratch/sd/s/scalandr/gw_ml_model/"
    "files_generation/files_log_mask/CNV/"
    "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_2013-01-19-64800.nc"
)

ds_grid = xr.open_dataset(grid_file)

lat = ds_grid["lat"].values
lon = ds_grid["lon"].values

plot_configs = {
    "snapshot": lambda x, ivar: x[T_IDX, :, ivar, :].mean(axis=-1),
    "time_mean": lambda x, ivar: x[:, :, ivar, :].mean(axis=(0, -1)),
}

for plot_name, reducer in plot_configs.items():

    fig, axes = plt.subplots(NVAR, 3, figsize=(18, 12), subplot_kw={"projection": ccrs.Robinson()})

    field_scatter_rows = []
    diff_scatter_rows = []

    for ivar in range(NVAR):
        true_map = reducer(y_true_phys, ivar)
        hurdle_map = reducer(y_hurdle_phys, ivar)
        diff_map = hurdle_map - true_map

        vmax_field = np.nanpercentile(np.abs(np.concatenate([true_map, hurdle_map])), 99)
        vmax_diff = np.nanpercentile(np.abs(diff_map), 99)

        data_list = [true_map, hurdle_map, diff_map]
        title_list = ["True", "Predicted (Hurdle)", "Difference"]

        row_field_sc = None
        row_diff_sc = None

        for j in range(3):
            ax = axes[ivar, j]
            ax.set_global()
            ax.coastlines(linewidth=0.5)

            if j < 2:
                sc = ax.scatter(
                    lon,
                    lat,
                    c=data_list[j],
                    s=0.5,
                    cmap="RdBu_r",
                    vmin=-vmax_field,
                    vmax=vmax_field,
                    transform=ccrs.PlateCarree())
                row_field_sc = sc
            else:
                sc = ax.scatter(
                    lon,
                    lat,
                    c=data_list[j],
                    s=0.5,
                    cmap="RdBu_r",
                    vmin=-vmax_diff,
                    vmax=vmax_diff,
                    transform=ccrs.PlateCarree())
                row_diff_sc = sc

            if ivar == 0:
                ax.set_title(title_list[j])

            if j == 0:
                ax.text(
                    -0.12,
                    0.5,
                    VAR_NAMES[ivar],
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=12,
                    fontweight="bold",
                    transform=ax.transAxes)

        field_scatter_rows.append(row_field_sc)
        diff_scatter_rows.append(row_diff_sc)

    plt.tight_layout()

    cb_height = 0.008
    cb_pad = 0.018

    for ivar in range(NVAR):
        pos0 = axes[ivar, 0].get_position()
        pos1 = axes[ivar, 1].get_position()
        pos2 = axes[ivar, 2].get_position()
        cb_width = pos0.width * 0.8

        # True + Predicted colorbar
        field_center = 0.5 * (pos0.x0 + pos1.x1)
        cax_field = fig.add_axes([field_center - cb_width / 2, pos0.y0 - cb_pad, cb_width, cb_height])
        fig.colorbar(field_scatter_rows[ivar], cax=cax_field, orientation="horizontal")

        # Difference colorbar
        diff_center = pos2.x0 + pos2.width / 2
        cax_diff = fig.add_axes([diff_center - cb_width / 2, pos2.y0 - cb_pad, cb_width, cb_height])
        fig.colorbar(diff_scatter_rows[ivar], cax=cax_diff, orientation="horizontal")

    if plot_name == "snapshot":
        outfile = f"{SAVE_DIR}/hurdle_field_timestep_t{T_IDX}.png"
    else:
        outfile = f"{SAVE_DIR}/hurdle_field_time_mean.png"
    plt.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {outfile}")

# ============================================================
# HURDLE METRICS
# ============================================================

# Global
truth = y_true_phys.ravel()
pred = y_hurdle_phys.ravel()
error = pred - truth

rmse_hurdle = np.sqrt(np.mean(error**2))
bias = np.mean(error)
rmse_baseline = np.sqrt(np.mean(truth**2))
skill = 1.0 - rmse_hurdle / rmse_baseline

abs_pred = np.abs(pred)
cutoff = np.percentile(abs_pred, 99.99)
mask_trim = abs_pred <= cutoff
rmse_trim = np.sqrt(np.mean(error[mask_trim]**2))
bias_trim = np.mean(error[mask_trim])
baseline_trim = np.sqrt(np.mean(truth[mask_trim]**2))
skill_trim = 1.0 - rmse_trim / baseline_trim

print("\n====================================")
print("HURDLE METRICS")
print("====================================")

print(f"RMSE (hurdle)      : {rmse_hurdle:.6e}")
print(f"Bias               : {bias:.6e}")
print(f"RMSE (zero model)  : {rmse_baseline:.6e}")
print(f"Skill score        : {skill:.4f}")

print("\n--- Trimmed metrics (99.99%) ---")
print(f"Cutoff          : {cutoff:.6e}")
print(f"RMSE trimmed    : {rmse_trim:.6e}")
print(f"Bias trimmed    : {bias_trim:.6e}")
print(f"Skill trimmed   : {skill_trim:.4f}")

# Per-variable
for ivar, name in enumerate(VAR_NAMES):
    truth = y_true_phys[:, :, ivar, :].ravel()
    pred = y_hurdle_phys[:, :, ivar, :].ravel()
    err = pred - truth

    rmse = np.sqrt(np.mean(err**2))
    bias = np.mean(err)
    rmse_zero = np.sqrt(np.mean(truth**2))
    skill = 1.0 - rmse / rmse_zero

    abs_pred = np.abs(pred)
    cutoff = np.percentile(abs_pred, 99.99)
    mask_trim = abs_pred <= cutoff
    rmse_trim = np.sqrt(np.mean(err[mask_trim]**2))
    bias_trim = np.mean(err[mask_trim])
    baseline_trim = np.sqrt(np.mean(truth[mask_trim]**2))
    skill_trim = 1.0 - rmse_trim / baseline_trim

    print(f"\n{name}")
    print(f"RMSE      : {rmse:.6e}")
    print(f"Bias      : {bias:.6e}")
    print(f"Baseline  : {rmse_zero:.6e}")
    print(f"Skill     : {skill:.4f}")

    print("\n--- Trimmed metrics (99.99%) ---")
    print(f"RMSE      : {rmse_trim:.6e}")
    print(f"Bias      : {bias_trim:.6e}")
    print(f"Baseline  : {baseline_trim:.6e}")
    print(f"Skill     : {skill_trim:.4f}")

# ============================================================
# ACTIVE FRACTION CONSISTENCY
# ============================================================

grid_file = "/pscratch/sd/s/scalandr/test2/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.2013-01-19-64800.nc"
ds_grid = xr.open_dataset(grid_file)
pressure_levels = ds_grid["lev"].values

active_true = np.abs(y_true) > ACTIVE_THRESHOLD

y_pred_binary = y_pred_binary.reshape(y_pred_binary.shape[0], y_pred_binary.shape[1], NVAR, nlev)
active_pred = y_pred_binary.astype(bool)

active_frac_true = active_true.mean()
active_frac_pred = active_pred.mean()

delta = active_frac_pred - active_frac_true

print("\n======================================")
print("ACTIVE FRACTION CONSISTENCY")
print("======================================")

print(f"True active fraction      : {active_frac_true:.6f}")
print(f"Predicted active fraction : {active_frac_pred:.6f}")
print(f"Delta                     : {delta:+.6f}")

fig, axes = plt.subplots(1, NVAR, figsize=(10, 5), sharey=True)

if NVAR == 1:
    axes = [axes]

for ivar, name in enumerate(VAR_NAMES):
    true_frac_lev = active_true[:, :, ivar, :].mean(axis=(0, 1))
    pred_frac_lev = active_pred[:, :, ivar, :].mean(axis=(0, 1))

    ax = axes[ivar]
    ax.plot(true_frac_lev, pressure_levels, label="True")
    ax.plot(pred_frac_lev, pressure_levels, "--", label="Predicted")
    ax.fill_betweenx(pressure_levels, true_frac_lev, pred_frac_lev, alpha=0.2, label="Gap")
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_title(name)
    ax.set_xlabel("Active fraction")
    if ivar == 0:
        ax.set_ylabel("Pressure (hPa)")
    ax.grid()
    ax.legend()

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "pipeline_active_fraction_by_level.png"), dpi=150)
plt.close()
