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

SAVE_DIR = "eval/6years/hurdle/"
os.makedirs(SAVE_DIR, exist_ok=True)

CLASSIFIER_THRESHOLD = 0.5

NVAR = 3
VAR_NAMES = ["ORO_TEND_U","ORO_TEND_V","ORO_TEND_T"]

T_IDX = 0

EPSILON = 1e-10

# ============================================================
# LOAD NORMALIZATION STATS
# ============================================================

# Must match training
stats = {
    "ORO_TEND_U": {
        "mean": -1.978525e+00,
        "std": 8.086098e+00,
    },
    "ORO_TEND_V": {
        "mean": 1.356883e-01,
        "std": 8.140373e+00,
    },
    "ORO_TEND_T": {
        "mean": 1.016763e+01,
        "std": 4.080527e+00,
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

classifier_ckpt_path = ( "classifier/cls_only/torch_saved_models/6years/ORO/classifier_1x1_global_global_e3sm__train_epoch50.pt")
regressor_ckpt_path = ("torch_saved_models/log_mask/6years/ann_1x1_global_global_e3sm__train_epoch50.pt")

# ============================================================
# LOAD TEST FILES
# ============================================================

test_files = []

idir = "files_generation/files_log_mask/ORO/6years/"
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

active_true = np.mean(np.abs(y_true) > 1e-12)
active_pred = np.mean(y_pred_binary)
print("True active fraction :", active_true)
print("Pred active fraction :", active_pred)

false_positive_rate = ((y_pred_binary == 1) & (np.abs(y_true) < 1e-12)).mean()
false_negative_rate = ((y_pred_binary == 0) & (np.abs(y_true) > 1e-12)).mean()
print("false_positive_rate:", false_positive_rate)
print("false_negative_rate:", false_negative_rate)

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

for ivar, name in enumerate(VAR_NAMES):
    vals = y_pred_regressor[:, :, ivar*nlev:(ivar+1)*nlev]

    print(name)
    print("mean =", vals.mean())
    print("std  =", vals.std())
    print("min  =", vals.min())
    print("max  =", vals.max())

for ivar, name in enumerate(VAR_NAMES):
    mean = stats[name]["mean"]
    std  = stats[name]["std"]
    y_true[:, :, ivar, :] = inverse_signed_log_standardization(y_true[:, :, ivar, :], mean, std)
    y_hurdle[:, :, ivar, :] = inverse_signed_log_standardization(y_hurdle[:, :, ivar, :], mean, std)

for ivar, name in enumerate(VAR_NAMES):
    truth = y_true[:, :, ivar, :]
    pred  = y_hurdle[:, :, ivar, :]

    print("\n", name)
    print("truth")
    print(" min =", np.nanmin(truth))
    print(" max =", np.nanmax(truth))
    print(" rms =", np.sqrt(np.mean(truth**2)))
    print("pred")
    print(" min =", np.nanmin(pred))
    print(" max =", np.nanmax(pred))
    print(" rms =", np.sqrt(np.mean(pred**2)))

    p99 = np.nanpercentile(np.abs(pred), 99)
    p999 = np.nanpercentile(np.abs(pred), 99.9)

    print(" pred p99  =", p99)
    print(" pred p999 =", p999)

# ============================================================
# PREDICTED VS. TRUE FIELD — SINGLE TIMESTEP
# ============================================================

grid_file = (
    "/pscratch/sd/s/scalandr/gw_ml_model/"
    "files_generation/files_log_mask/ORO/6years/"
    "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_2013-01-19-64800.nc"
)

ds_grid = xr.open_dataset(grid_file)

lat = ds_grid["lat"].values
lon = ds_grid["lon"].values

fig, axes = plt.subplots(NVAR, 3, figsize=(18, 12), subplot_kw={"projection": ccrs.Robinson()})

for ivar in range(NVAR):
    true_map = y_true[T_IDX, :, ivar, :].mean(axis=-1)
    hurdle_map = y_hurdle[T_IDX, :, ivar, :].mean(axis=-1)
    diff_map = hurdle_map - true_map

    vmax_field = np.nanpercentile(np.abs(np.concatenate([true_map, hurdle_map])), 99)
    vmax_diff = np.nanpercentile(np.abs(diff_map), 99)

    data_list = [true_map, hurdle_map, diff_map]
    title_list = ["True", "Predicted (Hurdle)", "Difference"]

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

plt.tight_layout()
plt.savefig(
    f"{SAVE_DIR}/hurdle_field_timestep_t{T_IDX}.png",
    dpi=200,
    bbox_inches="tight",
)
plt.close()

print(f"Saved: "f"{SAVE_DIR}/hurdle_field_timestep_t{T_IDX}.png")

# ============================================================
# HURDLE METRICS
# ============================================================

# Global
truth = y_true.ravel()
pred = y_hurdle.ravel()
error = pred - truth

rmse_hurdle = np.sqrt(np.mean(error**2))
bias = np.mean(error)
rmse_baseline = np.sqrt(np.mean(truth**2))
skill = 1.0 - rmse_hurdle / rmse_baseline

print("\n====================================")
print("HURDLE METRICS")
print("====================================")

print(f"RMSE (hurdle)      : {rmse_hurdle:.6e}")
print(f"Bias               : {bias:.6e}")
print(f"RMSE (zero model)  : {rmse_baseline:.6e}")
print(f"Skill score        : {skill:.4f}")

# Per-variable
for ivar, name in enumerate(VAR_NAMES):
    truth = y_true[:, :, ivar, :].ravel()
    pred = y_hurdle[:, :, ivar, :].ravel()
    err = pred - truth

    rmse = np.sqrt(np.mean(err**2))
    bias = np.mean(err)
    rmse_zero = np.sqrt(np.mean(truth**2))
    skill = 1.0 - rmse / rmse_zero

    print(f"\n{name}")
    print(f"RMSE      : {rmse:.6e}")
    print(f"Bias      : {bias:.6e}")
    print(f"Baseline  : {rmse_zero:.6e}")
    print(f"Skill     : {skill:.4f}")
