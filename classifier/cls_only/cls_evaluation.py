import os
import glob
import torch
import torch.nn as nn
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from datetime import datetime, timedelta

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve
import seaborn as sns

sys.path.append("utils/")
from dataloader_definition import Dataset_ANN_CNN
from model_definition import ZeroClassifier

# ---------------- INVERSE TRANSFORMS ----------------
def inverse_standardization(var, mean, std):
    std_safe = xr.where(std < 1e-14, 1.0, std)
    return var * std_safe + mean

EPSILON=1e-10
def inverse_signed_log_transform(var, eps=EPSILON):
    return xr.apply_ufunc(
        lambda x: np.sign(x) * eps * np.expm1(np.abs(x)),
        var,
        dask="parallelized",
        output_dtypes=[var.dtype],
    )

def inverse_output_transform(var, mask, mean, std, apply_log=True, apply_standardization=True):
    # only invert active points
    active = var.where(mask)
    if apply_standardization:
        active = inverse_standardization(active, mean, std)
    if apply_log:
        active = inverse_signed_log_transform(active)
    # restore zeros exactly
    out = xr.where(mask, active, 0.0)
    return out

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- OUTPUT DIR ----------------
frt_tend=False
outdir = "eval/6years/CNV/"
os.makedirs(outdir, exist_ok=True)

# ---------------- LOAD CHECKPOINT ----------------
ckpt_path = "torch_saved_models/6years/CNV/classifier_1x1_global_global_e3sm__train_epoch50.pt"
ckpt = torch.load(ckpt_path, map_location="cpu")

print("Loaded checkpoint for epoch:", ckpt["epoch"])
print("Keys:", ckpt.keys())
print("Loss train history length:", len(ckpt["loss_train"]))
print("Loss test history length:", len(ckpt["loss_test"]))

# ---------------- LOSS CURVES ----------------
loss_train = ckpt["loss_train"]
loss_test  = ckpt["loss_test"]

fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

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
plt.savefig(f"{outdir}/loss_curves.png", dpi=150)
plt.close()

# ---------------- LOAD TEST DATA ----------------
test_files = []

idir = '../../files_generation/files_log_mask/CNV/'
pattern = os.path.join(idir, "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_*.nc")

for filepath in sorted(glob.glob(pattern)):
    filename = os.path.basename(filepath)
    date_part = filename.split("_")[-1].replace(".nc", "")
    year = int(date_part.split("-")[0])

    if year in [2012, 2013]:
        test_files.append(filepath)

print(f"Number of test files: {len(test_files)}")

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

# ---------------- RECREATE MODEL ----------------
model = ZeroClassifier(
    idim=idim,
    hdim=hdim,
    odim=odim,
    dropout=0.1
)

model.load_state_dict(ckpt["model_state_dict"])
model.to(device)
model.eval()

# ---------------- EVALUATION ----------------
all_logits = []
all_trues = []
all_probs_structured = []
all_true_structured = []

THRESH = 1e-12

with torch.no_grad():

    for inp, out in testloader:

        S = inp.shape
        ntime = S[0]
        ncol  = S[1]

        inp = inp.reshape(S[0] * S[1], S[2]).float().to(device)
        out = out.reshape(S[0] * S[1], -1).float().to(device)

        logits = model(inp)

        all_logits.append(logits.cpu())
        all_trues.append(out.cpu())

        # restore structured shape: (time, ncol, lev)
        probs_structured = torch.sigmoid(logits)

        probs_structured = probs_structured.reshape(ntime, ncol, -1).cpu()
        out_structured = out.reshape(ntime, ncol, -1).cpu()

        all_probs_structured.append(probs_structured)
        all_true_structured.append(out_structured)

all_logits = torch.cat(all_logits)
all_trues = torch.cat(all_trues)
all_probs_structured = torch.cat(all_probs_structured, dim=0)
all_true_structured  = torch.cat(all_true_structured, dim=0)

print("all_logits.shape", all_logits.shape)
print("all_trues.shape ", all_trues.shape)
print("Structured probs shape :", all_probs_structured.shape)
print("Structured truth shape :", all_true_structured.shape)

# ---------------- CLASSIFICATION ----------------

# probabilities
probs = torch.sigmoid(all_logits)

# binary prediction at default threshold = 0.5
pred_class = (probs > 0.5).float()

# ground truth binary labels
true_class = (torch.abs(all_trues) >= THRESH).float()

# flatten for sklearn
y_true_binary = true_class.numpy().astype(int).ravel()
y_pred_binary = pred_class.numpy().astype(int).ravel()
y_pred_prob   = probs.numpy().ravel()

# binary truth/prediction in structured form
y_true_structured = (torch.abs(all_true_structured) >= THRESH).float()
y_pred_structured = (all_probs_structured > 0.5).float()

# pressure levels
grid_file = "/pscratch/sd/s/scalandr/test2/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run/training_6years.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.2013-01-19-64800.nc"
ds_grid = xr.open_dataset(grid_file)
pressure_levels = ds_grid["lev"].values

# reshape: (time, ncol, odim) -> (time, ncol, nvar, nlev)
nlev = len(pressure_levels)
nvar = odim // nlev
print("nvar =", nvar)
print("nlev =", nlev)
y_true_4d = y_true_structured.reshape(y_true_structured.shape[0], y_true_structured.shape[1], nvar, nlev)
y_pred_4d = y_pred_structured.reshape(y_pred_structured.shape[0], y_pred_structured.shape[1], nvar, nlev)

# predicted probabilities in structured form
y_prob_4d = all_probs_structured.reshape(all_probs_structured.shape[0], all_probs_structured.shape[1], nvar, nlev)

# ============================================================
# 1. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true_binary, y_pred_binary)

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['pred zero', 'pred active'],
    yticklabels=['true zero', 'true active'],
    ax=ax
)

ax.set_title('Classifier Confusion Matrix')
ax.set_xlabel('Predicted')
ax.set_ylabel('True')

plt.tight_layout()
plt.savefig(f"{outdir}/confusion_matrix.png", dpi=150)
plt.close()

print("\n--- Classification Report ---")
print(
    classification_report(
        y_true_binary,
        y_pred_binary,
        target_names=['zero', 'active']
    )
)

# ============================================================
# 2. PRECISION / RECALL / F1 FOR ACTIVE CLASS
# ============================================================

# overall
p, r, f1_active, _ = precision_recall_fscore_support(
    y_true_binary,
    y_pred_binary,
    pos_label=1,
    average='binary'
)

print("\n--- Active Class Metrics ---")
print(f"Precision_active : {p:.4f}")
print(f"Recall_active    : {r:.4f}")
print(f"F1_active        : {f1_active:.4f}")

# per-variable
var_names = ["FRT_TEND_U", "FRT_TEND_V", "FRT_TEND_T"]

for ivar in range(nvar):

    # select one variable with shape (time, ncol, nlev)
    y_true_var = y_true_4d[:, :, ivar, :]
    y_pred_var = y_pred_4d[:, :, ivar, :]

    # flatten
    y_true_flat = y_true_var.numpy().astype(int).ravel()
    y_pred_flat = y_pred_var.numpy().astype(int).ravel()

    # metrics
    p_var, r_var, f1_var, _ = precision_recall_fscore_support(
        y_true_flat,
        y_pred_flat,
        pos_label=1,
        average='binary',
        zero_division=0
    )

    print(f"\n{var_names[ivar]}")
    print(f"Precision_active : {p_var:.4f}")
    print(f"Recall_active    : {r_var:.4f}")
    print(f"F1_active        : {f1_var:.4f}")

# ============================================================
# 3. THRESHOLD SENSITIVITY
# ============================================================

precision_curve, recall_curve, thresholds = precision_recall_curve(y_true_binary, y_pred_prob)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# ---------------- Precision-Recall Curve ----------------

axes[0].plot(recall_curve, precision_curve)
axes[0].set_xlabel('Recall')
axes[0].set_ylabel('Precision')
axes[0].set_title('Precision-Recall Curve')
axes[0].grid()

# ---------------- F1 vs Threshold ----------------

f1_scores = (
    2
    * precision_curve[:-1]
    * recall_curve[:-1]
    / (precision_curve[:-1] + recall_curve[:-1] + 1e-8)
)

best_idx = np.argmax(f1_scores)
best_thresh = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

axes[1].plot(thresholds, f1_scores)
axes[1].axvline(0.5, color='r', linestyle='--', label='default threshold')
#axes[1].axvline(best_thresh, color='g', linestyle='--', label=f'best threshold = {best_thresh:.3f}')

axes[1].set_xlabel('Threshold')
axes[1].set_ylabel('F1')
axes[1].set_title('F1 vs Threshold')
axes[1].legend()
axes[1].grid()
plt.tight_layout()
plt.savefig(f"{outdir}/threshold_sensitivity.png", dpi=150)
plt.close()

# ============================================================
# 4. CLASSIFIER CALIBRATION (RELIABILITY DIAGRAM) FRT ONLY
# ============================================================

if frt_tend:
    fig, axes = plt.subplots(1, nvar, figsize=(5*nvar, 5))

    if nvar == 1:
        axes = [axes]

    for ivar, ax in enumerate(axes):

        # binary truth for this variable
        y_true_var = y_true_4d[:, :, ivar, :].numpy().astype(int).ravel()

        # predicted probabilities for this variable
        y_prob_var = y_prob_4d[:, :, ivar, :].numpy().ravel()

        prob_true, prob_pred = calibration_curve(y_true_var, y_prob_var, n_bins=15, strategy="quantile")

        ax.plot(prob_pred, prob_true, marker="o", linewidth=2, label="Model")
        ax.plot([0, 1], [0, 1], linestyle="--", color="k", label="Perfect calibration")
        ax.fill_between(
            [0, 1],
            [-0.05, 0.95],
            [0.05, 1.05],
            alpha=0.15,
            color="gray",
            label="±0.05 band"
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed active fraction")
        ax.set_title(f"Reliability Diagram\n{var_names[ivar]}")
        ax.grid()

        if ivar == 0:
            ax.legend()

    plt.tight_layout()
    plt.savefig(f"{outdir}/reliability_diagram_per_variable.png", dpi=150)
    plt.close()

# ============================================================
# 5. ACTIVITY FRACTION BY PRESSURE LEVEL
# ============================================================

# mean over (time, ncol) per variables
true_frac_var = y_true_4d.mean(dim=(0,1)).numpy()
pred_frac_var = y_pred_4d.mean(dim=(0,1)).numpy()

#plot
fig, axes = plt.subplots(1, nvar, figsize=(5*nvar, 8), sharey=True)

if nvar == 1:
    axes = [axes]

for ivar, ax in enumerate(axes):
    ax.plot(true_frac_var[ivar], pressure_levels, label='True', color='black', linewidth=2)
    ax.plot(pred_frac_var[ivar], pressure_levels, label='Predicted', color='red', linestyle='--', linewidth=2)
    ax.set_yscale('log')
    ax.invert_yaxis()
    ax.set_title(f'Variable {ivar}')
    ax.grid()

axes[0].set_ylabel('Pressure (hPa)')

for ax in axes:
    ax.set_xlabel('Active Fraction')

axes[0].legend()
plt.tight_layout()
plt.savefig(f"{outdir}/activity_fraction_by_level_per_variable.png", dpi=150)
plt.close()

# ============================================================
# 6. ACTIVITY FRACTION MAP — SINGLE TIMESTEP
# ============================================================

import cartopy.crs as ccrs

# ------------------------------------------------------------
# Choose timestep
# ------------------------------------------------------------

t_idx = 0

# ------------------------------------------------------------
# Grid coordinates
# ------------------------------------------------------------

grid_file = "/pscratch/sd/s/scalandr/gw_ml_model/files_generation/files_log_mask/CNV/ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_2013-01-19-64800.nc"

ds_grid = xr.open_dataset(grid_file)
lat = ds_grid["lat"].values
lon = ds_grid["lon"].values

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

fig, axes = plt.subplots(
    nvar,
    2,
    figsize=(14, 4 * nvar),
    subplot_kw={'projection': ccrs.Robinson(central_longitude=180)}
)

# handle nvar = 1 case
if nvar == 1:
    axes = np.expand_dims(axes, axis=0)

for ivar in range(nvar):
    true_map = y_true_4d[t_idx, :, ivar, :].mean(dim=-1).numpy()
    pred_map = y_pred_4d[t_idx, :, ivar, :].mean(dim=-1).numpy()

    # --------------------------------------------------------
    # Plot true / predicted
    # --------------------------------------------------------

    for j, (data, title) in enumerate([
        (true_map, "True"),
        (pred_map, "Predicted")
    ]):

        ax = axes[ivar, j]

        ax.set_global()

        sc = ax.scatter(
            lon,
            lat,
            c=data,
            s=1.0,
            transform=ccrs.PlateCarree(),
            cmap='RdBu_r',
            vmin=0,
            vmax=1
        )

        ax.coastlines()

        ax.set_title(f"{title} — {var_names[ivar]}")

#cbar = plt.colorbar(sc, ax=axes, orientation='horizontal', pad=0.06, fraction=0.04)
plt.tight_layout(rect=[0, 0.10, 1, 1])
cbar_ax = fig.add_axes([0.25, 0.05, 0.5, 0.02])
cbar = fig.colorbar(sc, cax=cbar_ax, orientation='horizontal')
cbar.set_label("Active fraction (vertical mean)")

plt.savefig(f"{outdir}/activity_map_timestep_per_variable.png", dpi=150, bbox_inches='tight')
plt.close()
