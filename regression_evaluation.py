import os
import sys
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

sys.path.append("utils/")

from dataloader_definition import Dataset_ANN_CNN
from model_definition import ANN_CNN

# ============================================================
# SETTINGS
# ============================================================

EPSILON = 1e-10
MASK_THRESHOLD = 1e-12

SAVE_DIR = "eval/6years/CNV/"
os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================
# VARIABLE NAMES
# ============================================================

titles = ["CNV_TEND_U", "CNV_TEND_V", "CNV_TEND_T"]
num_vars = len(titles)
go_thresholds = {
    "CNV_TEND_U": 0.15,
    "CNV_TEND_V": 0.15,
    "CNV_TEND_T": 0.05,
}

# ============================================================
# LOAD NORMALIZATION STATS
# ============================================================

# Must match training
#output_stats = {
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
#}

# ============================================================
# PRESSURE LEVELS
# ============================================================

grid_file = "/pscratch/sd/s/scalandr/test2/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.2013-01-19-64800.nc"
ds_grid = xr.open_dataset(grid_file)
pressure_levels = ds_grid["lev"].values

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
# LOAD CHECKPOINT
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

checkpoint_path = (
        "torch_saved_models/log_mask/6years/CNV/"
    "ann_1x1_global_global_e3sm__train_epoch50.pt"
)

ckpt = torch.load(checkpoint_path, map_location="cpu")

print("Loaded checkpoint epoch:", ckpt["epoch"])

# ============================================================
# PLOT TRAIN / TEST LOSSES
# ============================================================

loss_train = ckpt["loss_train"]
loss_test  = ckpt["loss_test"]

fig, axes = plt.subplots(2, 1, figsize=(5, 5), sharex=True)

# Train loss
axes[0].plot(loss_train, label="Train Loss", color="blue")
axes[0].set_title("Training Loss")
axes[0].set_ylabel("Loss")
axes[0].grid()

# Test loss
axes[1].plot(loss_test, label="Test Loss", color="orange")
axes[1].set_title("Test Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].grid()

plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "loss_curves.png"), dpi=150)
plt.close()

# ============================================================
# LOAD TEST DATA
# ============================================================

test_files = []

idir = "files_generation/files_log_mask/CNV/"
pattern = os.path.join(idir, "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_*.nc")

for filepath in sorted(glob.glob(pattern)):
    filename = os.path.basename(filepath)
    date_part = filename.split("_")[-1].replace(".nc", "")
    year = int(date_part.split("-")[0])

    if year in [2012,2013]:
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

levels = odim // num_vars

print("Levels:", levels)

# ============================================================
# MODEL
# ============================================================

model = ANN_CNN(
    idim=idim,
    odim=odim,
    hdim=hdim,
    dropout=0.1,
    stencil=1
)

model.load_state_dict(ckpt["model_state_dict"])

model.to(device)
model.eval()

# ============================================================
# EVALUATION
# ============================================================

all_preds = []
all_trues = []

with torch.no_grad():
    for inp, out in testloader:
        S = inp.shape
        inp = inp.reshape(S[0] * S[1], S[2]).float().to(device)
        out = out.reshape(S[0] * S[1], -1).float().to(device)

        pred = model(inp)

        all_preds.append(pred.cpu())
        all_trues.append(out.cpu())

all_preds = torch.cat(all_preds)
all_trues = torch.cat(all_trues)

print("Prediction shape:", all_preds.shape)

# ============================================================
# PREPARE FIGURES
# ============================================================

# ---------------------------------
# 1) Residual vs Predicted
# ---------------------------------

fig_resid, axes_resid = plt.subplots(1, num_vars, figsize=(6 * num_vars, 5), squeeze=False)
axes_resid = axes_resid[0]

# ---------------------------------
# 2) Error by Pressure Level
# ---------------------------------

fig_level, axes_level = plt.subplots(num_vars, 2, figsize=(10, 5 * num_vars), sharey=True)

# ---------------------------------
# 3) Magnitude Distribution
# ---------------------------------

fig_mag, axes_mag = plt.subplots(1, num_vars, figsize=(6 * num_vars, 4), squeeze=False)
axes_mag = axes_mag[0]

# ---------------------------------
# 4) Sign Error Rate by Magnitude
# ---------------------------------

fig_sign, axes_sign = plt.subplots(1, num_vars, figsize=(6 * num_vars, 4), squeeze=False)
axes_sign = axes_sign[0]

# ---------------------------------
# 5) Sign Accuracy Comparison
# ---------------------------------

fig_sign_compare, ax_sign_compare = plt.subplots(figsize=(7, 5))

# ============================================================
# LOOP OVER VARIABLES
# ============================================================

for i in range(num_vars):

    name = titles[i]

    print("\n======================================")
    print(name)
    print("======================================")

    start = i * levels
    end = (i + 1) * levels

    # --------------------------------------------------------
    # LOG-STANDARDIZED SPACE
    # --------------------------------------------------------

    pred_logstd = all_preds[:, start:end].numpy()
    true_logstd = all_trues[:, start:end].numpy()

    # --------------------------------------------------------
    # ACTIVE MASK
    # --------------------------------------------------------
    
    mask = np.abs(true_logstd) > MASK_THRESHOLD

    pred_active = pred_logstd[mask]
    true_active = true_logstd[mask]

    # --------------------------------------------------------
    # INVERSE TRANSFORM
    # --------------------------------------------------------

#    mean = output_stats[name]["mean"]
#    std = output_stats[name]["std"]

#    pred_phys = inverse_signed_log_standardization(pred_active, mean, std)
#    true_phys = inverse_signed_log_standardization(true_active, mean, std)

    # ========================================================
    # 1) RESIDUAL VS PREDICTED
    # ========================================================

    residuals = pred_active - true_active

    hb = axes_resid[i].hexbin(pred_active, residuals, gridsize=80, cmap="YlOrRd", mincnt=1, bins='log')
    axes_resid[i].axhline(0, color="black", linestyle="--")
    axes_resid[i].set_title(name)
    axes_resid[i].set_xlabel("Predicted (log-standardized)")

    if i == 0:
        axes_resid[i].set_ylabel("Residual (pred - true)")

    # ========================================================
    # 2) ERROR STRATIFIED BY PRESSURE LEVEL
    # ========================================================

    r2_per_lev = []
    rmse_per_lev = []

    for lev in range(levels):

        mask_lev = mask[:, lev]

        yt = true_logstd[:, lev][mask_lev]
        yp = pred_logstd[:, lev][mask_lev]

        if len(yt) < 10:
            r2_per_lev.append(np.nan)
            rmse_per_lev.append(np.nan)
            continue

        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - yt.mean()) ** 2)

        r2 = 1.0 - ss_res / ss_tot
        rmse = np.sqrt(np.mean((yt - yp) ** 2))
        r2_per_lev.append(r2)
        rmse_per_lev.append(rmse)

    pressure_plot = pressure_levels[:levels]

    ax_r2 = axes_level[i, 0]
    ax_rmse = axes_level[i, 1]

    ax_r2.plot(r2_per_lev, pressure_plot)
    ax_r2.invert_yaxis()
    ax_r2.set_yscale("log")
    ax_r2.set_title(f"{name} : R²")
    ax_r2.set_xlabel("R²")
    if i == 0:
        ax_r2.set_ylabel("Pressure (hPa)")
    ax_r2.grid()

    ax_rmse.plot(rmse_per_lev, pressure_plot)
    ax_rmse.invert_yaxis()
    ax_rmse.set_yscale("log")
    ax_rmse.set_title(f"{name} : RMSE")
    ax_rmse.set_xlabel("RMSE")
    ax_rmse.grid()

    # ========================================================
    # 3) PREDICTED VS TRUE MAGNITUDE DISTRIBUTION
    # ========================================================

    log_true = np.log10(np.abs(true_active) + 1e-45)
    log_pred = np.log10(np.abs(pred_active) + 1e-45)

    bins = np.linspace(min(log_true.min(), log_pred.min()), max(log_true.max(), log_pred.max()),80)

    axes_mag[i].hist(log_true, bins=bins, alpha=0.5, density=True, label="True")
    axes_mag[i].hist(log_pred, bins=bins, alpha=0.5, density=True, label="Predicted")
    axes_mag[i].set_title(name)
    axes_mag[i].set_xlabel("log10(|value|)")
    if i == 0:
        axes_mag[i].set_ylabel("Density")
    axes_mag[i].legend()

    # ========================================================
    # 4) SIGN ERROR RATE BY MAGNITUDE
    # ========================================================

    yt = true_active
    yp = pred_active

    log_mag = np.log10(np.abs(yt) + 1e-45)
    sign_wrong = (np.sign(yt) != np.sign(yp)).astype(float)
    bins = np.linspace(log_mag.min(), log_mag.max(), 30)
    bin_idx = np.digitize(log_mag, bins)

    bin_centers = []
    error_rates = []

    for b in range(1, len(bins)):
        idx = (bin_idx == b)
        if idx.sum() < 10:
            continue

        bin_centers.append(0.5 * (bins[b - 1] + bins[b]))
        error_rates.append(sign_wrong[idx].mean())

    axes_sign[i].plot(bin_centers, error_rates, marker="o")
    axes_sign[i].axhline(0.05, color="red", linestyle="--", label="5% threshold")
    axes_sign[i].set_title(name)
    axes_sign[i].set_xlabel("log10(|y_true|)")

    if i == 0:
        axes_sign[i].set_ylabel("Sign error rate")

    axes_sign[i].grid()
    axes_sign[i].legend()

    # ========================================================
    # 5) SIGN ACCURACY BY MAGNITUDE (COMPARISON)
    # ========================================================

    #sign_accuracy = 1.0 - np.array(error_rates)
    #ax_sign_compare.plot(bin_centers, sign_accuracy, marker="o", label=name)
    ax_sign_compare.plot(bin_centers, error_rates, marker="o", linewidth=2, label=name)
    ax_sign_compare.axhline(go_thresholds[name], linestyle="--", linewidth=1)

# ============================================================
# SAVE FIGURE 1
# ============================================================

cbar = fig_resid.colorbar(hb, ax=axes_resid, shrink=0.9)
cbar.set_label("count")

fig_resid.suptitle("Residual vs Predicted")
fig_resid.tight_layout()
fig_resid.savefig(os.path.join(SAVE_DIR, "residual_vs_predicted.png"), dpi=150)

plt.close(fig_resid)

# ============================================================
# SAVE FIGURE 2
# ============================================================

fig_level.suptitle("Regression Error by Pressure Level")
fig_level.tight_layout()
fig_level.savefig(os.path.join(SAVE_DIR, "error_by_level.png"), dpi=150)

plt.close(fig_level)

# ============================================================
# SAVE FIGURE 3
# ============================================================

fig_mag.suptitle("Predicted vs True Magnitude Distribution")
fig_mag.tight_layout()
fig_mag.savefig(os.path.join(SAVE_DIR, "magnitude_distribution.png"), dpi=150)

plt.close(fig_mag)

# ============================================================
# SAVE FIGURE 4
# ============================================================

fig_sign.suptitle("Sign Error Rate by Magnitude")
fig_sign.tight_layout()
fig_sign.savefig(os.path.join(SAVE_DIR, "sign_error_by_magnitude_allvars.png"), dpi=150)

plt.close(fig_sign)

# ============================================================
# SAVE FIGURE 5
# ============================================================

ax_sign_compare.set_title("Sign Error Rate by Magnitude (Variable Comparison)")
ax_sign_compare.set_xlabel("log10(|y_true|)")
ax_sign_compare.set_ylabel("Sign Error Rate")
#ax_sign_compare.set_ylim(0.0, 1.05)
ax_sign_compare.grid()
ax_sign_compare.legend()

fig_sign_compare.tight_layout()
fig_sign_compare.savefig(os.path.join(SAVE_DIR, "sign_accuracy_comparison.png"), dpi=150)

plt.close(fig_sign_compare)

print("\nDONE")
print("Saved diagnostics to:", SAVE_DIR)
