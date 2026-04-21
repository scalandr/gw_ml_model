# evaluate_checkpoint.py
import torch
import torch.nn as nn
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from pathlib import Path
import sys
from datetime import datetime, timedelta

sys.path.append("utils/")
from dataloader_definition import Dataset_ANN_CNN
from model_definition import ANN_with_ZeroClassifier

# ------------- INVERSE TRANSFORMATION ------------
APPLY_LOG_TO_OUTPUTS = False
EPSILON = 1e-8

def inverse_signed_log_transform(var, eps=EPSILON):
    return np.sign(var) * eps * (np.expm1(np.abs(var)))

# ---------------- LOAD CHECKPOINT ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

ckpt = torch.load("torch_saved_models/exact_zero_simpler_cl/ann_1x1_global_global_e3sm__train_epoch50.pt", map_location="cpu")
print("Loaded checkpoint for epoch:", ckpt["epoch"])
print("Keys:", ckpt.keys())
print("Loss train history length:", len(ckpt["loss_train"]))
print("Loss test history length:", len(ckpt["loss_test"]))

# ----------------- LOAD TEST DATA -----------------
# Testing: 4th week of Jan 2012
start_date = datetime(2012, 1, 1)
end_date = datetime(2012, 1, 28)
idir = '../files_generation/files_no_output_standard/'

test_files = []

for i in range((end_date - start_date).days + 1):
    date = start_date + timedelta(days=i)
    filename = f"{idir}ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_{date.strftime('%Y-%m-%d')}.nc"

    if i > 20:  # last week → testing
        test_files.append(filename)

testset = Dataset_ANN_CNN(files=test_files, domain="global", vertical="global", stencil=1, manual_shuffle=False)
testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False, num_workers=4) #, pin_memory=True)

idim = testset.idim
odim = testset.odim
hdim = 4 * idim

# ----------------- RECREATE MODEL -----------------
model = ANN_with_ZeroClassifier(idim=idim, odim=odim, hdim=hdim, dropout=0.1, stencil=1)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device)
model.eval()

# ----------------- EVALUATION -----------------
all_preds = []
all_trues = []
all_logits = []

with torch.no_grad():
    for inp, out in testloader:
        S = inp.shape  # (batch, ncol, idim)

        inp = inp.reshape(S[0]*S[1], S[2]).float().to(device)
        out = out.reshape(S[0]*S[1], -1).float().to(device)

        logits, pred = model(inp)

        all_preds.append(pred.cpu())
        all_trues.append(out.cpu())
        all_logits.append(logits.cpu())

all_preds = torch.cat(all_preds)
all_trues = torch.cat(all_trues)
all_logits = torch.cat(all_logits)

print('all_preds.shape', all_preds.shape)
print('all_trues.shape', all_trues.shape)
print('all_logits.shape', all_logits.shape)

# ----------------- CLASSIFIER PROCESSING -----------------
probs = torch.sigmoid(all_logits)
pred_class = (probs > 0.5).float()

# define "true zero vs non-zero"
true_class = (all_trues != 0).float()
#THRESH = 1e-12
#true_class = (torch.abs(all_trues) >= THRESH).float()
nz_mask = (true_class == 1)

# final gated prediction
final_preds = all_preds * pred_class

# ----------------- CALIBRATION PLOT -----------------
probs_np = probs.cpu().numpy().flatten()
labels_np = true_class.cpu().numpy().flatten()

nbins = 20
bins = np.linspace(0, 1, nbins + 1)

bin_centers = 0.5 * (bins[:-1] + bins[1:])
prob_true = np.zeros(nbins)
prob_pred = np.zeros(nbins)

for i in range(nbins):
    mask = (probs_np >= bins[i]) & (probs_np < bins[i+1])

    if np.sum(mask) > 0:
        prob_true[i] = labels_np[mask].mean()
        prob_pred[i] = probs_np[mask].mean()
    else:
        prob_true[i] = np.nan
        prob_pred[i] = np.nan

plt.figure(figsize=(6,6))
plt.plot([0,1], [0,1], 'k--', label="Perfect calibration")
plt.plot(prob_pred, prob_true, 'o-', label="Model")

plt.xlabel("Predicted probability")
plt.ylabel("True frequency")
plt.title("Calibration Plot")
plt.legend()
plt.grid()
plt.savefig("eval/exact_zero_simpler_cl/calibration_plot.png")

plt.figure()
plt.hist(probs_np, bins=50)
plt.xlabel("Predicted probability")
plt.ylabel("Count")
plt.title("Probability Distribution")
plt.yscale("log")
plt.savefig("eval/exact_zero_simpler_cl/probability_histogram.png")

plt.close()

# ----------------- CLASSIFICATION METRICS -----------------
TP = ((pred_class == 1) & (true_class == 1)).sum().item()
TN = ((pred_class == 0) & (true_class == 0)).sum().item()
FP = ((pred_class == 1) & (true_class == 0)).sum().item()
FN = ((pred_class == 0) & (true_class == 1)).sum().item()

accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-12)
precision = TP / (TP + FP + 1e-12)
recall = TP / (TP + FN + 1e-12)
f1 = 2 * precision * recall / (precision + recall + 1e-12)

print("\n--- Classification Metrics ---")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

# ----------------- SPARSITY STATS -----------------
true_zero_frac = (true_class == 0).float().mean().item()
pred_zero_frac = (pred_class == 0).float().mean().item()

print("\n--- Sparsity ---")
print(f"True zero fraction: {true_zero_frac:.4f}")
print(f"Pred zero fraction: {pred_zero_frac:.4f}")

# ----------------- TRAINING & TEST LOSS CURVES -----------------
loss_train = ckpt["loss_train"]
loss_test  = ckpt["loss_test"]
loss_train_cls = ckpt["loss_train_cls"]
loss_train_reg = ckpt["loss_train_reg"]
loss_test_cls  = ckpt["loss_test_cls"]
loss_test_reg  = ckpt["loss_test_reg"]

#loss_train = np.concatenate([ckpt1["loss_train"], ckpt2["loss_train"]])
#loss_test  = np.concatenate([ckpt1["loss_test"],  ckpt2["loss_test"]])
#loss_train_cls = np.concatenate([ckpt1["loss_train_cls"], ckpt2["loss_train_cls"]])
#loss_train_reg = np.concatenate([ckpt1["loss_train_reg"], ckpt2["loss_train_reg"]])
#loss_test_cls  = np.concatenate([ckpt1["loss_test_cls"], ckpt2["loss_test_cls"]])
#loss_test_reg  = np.concatenate([ckpt1["loss_test_reg"], ckpt2["loss_test_reg"]])

epoch = ckpt["epoch"]

#loss_train = np.roll(loss_train, 1)
#loss_test  = np.roll(loss_test, 1)
#loss_train = loss_train[:epoch]
#loss_test  = loss_test[:epoch]
#loss_train_cls = np.roll(loss_train_cls, 1)
#loss_test_cls  = np.roll(loss_test_cls, 1)
#loss_train_cls = loss_train_cls[:epoch]
#loss_test_cls  = loss_test_cls[:epoch]
#loss_train_reg = np.roll(loss_train_reg, 1)
#loss_test_reg  = np.roll(loss_test_reg, 1)
#loss_train_reg = loss_train_reg[:epoch]
#loss_test_reg  = loss_test_reg[:epoch]

# Train Losses (3 subplots)
fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

axes[0].plot(loss_train, label="Train Total")
axes[0].set_title("Train Total Loss")
axes[0].set_ylabel("Loss")
axes[0].grid()

axes[1].plot(loss_train_cls, label="Train CLS", color='orange')
axes[1].set_title("Train Classification Loss")
axes[1].set_ylabel("Loss")
axes[1].grid()

axes[2].plot(loss_train_reg, label="Train REG", color='green')
axes[2].set_title("Train Regression Loss")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Loss")
axes[2].grid()

plt.tight_layout()
plt.savefig("eval/exact_zero_simpler_cl/train_curve.png")

# Test Losses (3 subplots)
fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True)

axes[0].plot(loss_test, label="Test Total")
axes[0].set_title("Test Total Loss")
axes[0].set_ylabel("Loss")
axes[0].grid()

axes[1].plot(loss_test_cls, label="Test CLS", color='orange')
axes[1].set_title("Test Classification Loss")
axes[1].set_ylabel("Loss")
axes[1].grid()

axes[2].plot(loss_test_reg, label="Test REG", color='green')
axes[2].set_title("Test Regression Loss")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Loss")
axes[2].grid()

plt.tight_layout()
plt.savefig("eval/exact_zero_simpler_cl/test_curve.png")

plt.close()

# ----------------- PER-VARIABLE METRICS -----------------
titles = [
    "FRT_TEND_U", "FRT_TEND_V", "FRT_TEND_T",
    "CNV_TEND_U", "CNV_TEND_V", "CNV_TEND_T",
    "ORO_TEND_U", "ORO_TEND_V", "ORO_TEND_T"
]

num_vars = 9
levels = odim // num_vars  # 1200 / 15 = 80

mse_fn = nn.MSELoss(reduction='mean')

mse_per_var = []
rmse_per_var = []
bias_per_var = []

print("\n--- PER-VARIABLE METRICS ---")

for i in range(num_vars):
    start = i * levels
    end = (i+1) * levels

    var_true = all_trues[:, start:end]
    var_raw  = all_preds[:, start:end]
    var_final = final_preds[:, start:end]
    var_mask = (nz_mask[:, start:end]).float()

    # ---------------- RAW (non-zero only → matches training)
    mse_raw_nz = ((var_raw - var_true)**2 * var_mask).sum() / (var_mask.sum() + 1e-8)
    rmse_raw_nz = torch.sqrt(mse_raw_nz).item()

    # ---------------- FINAL (non-zero only)
    mse_final_nz = ((var_final - var_true)**2 * var_mask).sum() / (var_mask.sum() + 1e-8)
    rmse_final_nz = torch.sqrt(mse_final_nz).item()

    # ---------------- FINAL (full field → real performance)
    mse_final_full = mse_fn(var_final, var_true).item()
    rmse_final_full = torch.sqrt(torch.tensor(mse_final_full)).item()

    print(f"{i+1}. {titles[i]}:")
    print(f"  RAW (nonzero)   -> MSE={mse_raw_nz:.6f}, RMSE={rmse_raw_nz:.6f}")
    print(f"  FINAL (nonzero) -> MSE={mse_final_nz:.6f}, RMSE={rmse_final_nz:.6f}")
    print(f"  FINAL (full)    -> MSE={rmse_final_full:.6f}, RMSE={rmse_final_full:.6f}")

# ----------------- CORRELATION & 1D HISTOGRAMS -----------------
fig, axes = plt.subplots(3, 3, figsize=(20, 12))
axes = axes.flatten()

print("\n--- CORRELATION & VARIANCE ---")

for i in range(num_vars):
    start = i * levels
    end = (i+1) * levels

    var_true = all_trues[:, start:end].numpy().flatten()
    var_raw  = all_preds[:, start:end].numpy().flatten()
    var_final = final_preds[:, start:end].numpy().flatten()

    # FINAL (full field)
    corr_final = np.corrcoef(var_true, var_final)[0,1]
    var_ratio_final = var_final.var() / (var_true.var() + 1e-12)

    # RAW (non-zero only)
    mask_nz = (var_true != 0)
    #mask_nz = (np.abs(var_true) >= THRESH)

    if mask_nz.sum() > 10:
        corr_raw_nz = np.corrcoef(var_true[mask_nz], var_raw[mask_nz])[0,1]
        var_ratio_raw_nz = var_raw[mask_nz].var() / (var_true[mask_nz].var() + 1e-12)
    else:
        corr_raw_nz = np.nan
        var_ratio_raw_nz = np.nan

    print(f"{i+1}. {titles[i]}:")
    print(f"  FINAL (full)   -> Corr={corr_final:.4f}, VarRatio={var_ratio_final:.4f}")
    print(f"  RAW (nonzero)  -> Corr={corr_raw_nz:.4f}, VarRatio={var_ratio_raw_nz:.4f}")

    missed_nz = ((var_true != 0) & (var_final == 0)).sum()
    total_nz = (var_true != 0).sum()
    #missed_nz = ((np.abs(var_true) >= THRESH) & (np.abs(var_final) < THRESH)).sum()
    #total_nz = ((np.abs(var_true) >= THRESH)).sum()

    print(f"  Missed nonzeros: {missed_nz}/{total_nz}")

    # Error
    error_raw = var_raw - var_true
    error_final = var_final - var_true

    axes[i].hist(error_raw, bins=50, alpha=0.5, label="RAW")
    axes[i].hist(error_final, bins=50, alpha=0.5, label="FINAL")
    axes[i].legend()
    axes[i].set_yscale("log")
    axes[i].set_title(titles[i])
    axes[i].set_xlabel("error")
    if i==0 or i==3 or i==6:
        axes[i].set_ylabel("frequency (log scale)")

plt.tight_layout()
plt.savefig("eval/exact_zero_simpler_cl/histogram_1D_per_var.png")
plt.close()

print("Evaluation complete.")
sys.exit()

# ----------------- TENDENCIES --------------------
if APPLY_LOG_TO_OUTPUTS:
# log transformation + no Q-related vars
    stats_dict = {
        "FRT_TEND_U": {"mean": -8.885506e-02, "std": 1.943670e+00},
        "FRT_TEND_V": {"mean": 1.673922e-03, "std": 1.792849e+00},
        "FRT_TEND_T": {"mean": 4.513942e-01, "std": 2.980486e+00},
    
        "CNV_TEND_U": {"mean": -2.018692e-03, "std": 9.242113e-01},
        "CNV_TEND_V": {"mean": -2.474469e-03, "std": 8.493465e-01},
        "CNV_TEND_T": {"mean": 1.373438e-01, "std": 1.321135e+00},
    
        "ORO_TEND_U": {"mean": -1.533049e-01, "std": 1.843884e+00},
        "ORO_TEND_V": {"mean": 4.831844e-02, "std": 1.785257e+00},
        "ORO_TEND_T": {"mean": 2.025882e+00, "std": 3.536806e+00},
    }
else:
# no Q-related vars
    stats_dict = {
        "FRT_TEND_U": {"mean": 4.129033e-06, "std": 5.300876e-04},
        "FRT_TEND_V": {"mean": -3.732358e-07, "std": 4.418483e-04},
        "FRT_TEND_T": {"mean": 1.198741e-03, "std": 2.563184e-02},

        "CNV_TEND_U": {"mean": 6.555830e-07, "std": 6.618114e-05},
        "CNV_TEND_V": {"mean": -3.315815e-07, "std": 5.466326e-05},
        "CNV_TEND_T": {"mean": 3.642933e-05, "std": 2.048441e-03},

        "ORO_TEND_U": {"mean": -3.408020e-06, "std": 7.406098e-05},
        "ORO_TEND_V": {"mean": 2.236849e-07, "std": 4.975804e-05},
        "ORO_TEND_T": {"mean": 8.591288e-05, "std": 8.472338e-04},
}

# reshape back to (time, ncol, odim)
ncol = testset.ncol
time_steps = all_preds.shape[0] // ncol

pred_reshaped = all_preds.reshape(time_steps, ncol, odim)
true_reshaped = all_trues.reshape(time_steps, ncol, odim)

# time selection
steps_per_day = 48
noon_offset = 24  # 12:00

sample_indices = [
    day * steps_per_day + noon_offset
    for day in range(7)
]

# get lat and lon for spatial plot
grid_file = "../test2/training_1month.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5/run/training_1month.FcaseControl101.F20TR.ne30pg2_r05_IcoswISC30E3r5.eam.h1.2012-01-01-00000.nc"

ds_grid = xr.open_dataset(grid_file)
lat = ds_grid["lat"].values
lon = ds_grid["lon"].values

# get area for vertical profile plot
area = ds_grid["area"].values
area_weights = area / area.sum()

# variable selection
var_id = 0
var_name = titles[var_id]

start = var_id * levels
end   = (var_id + 1) * levels

# store vertical profiles for all days
profiles_true = []
profiles_pred = []

for day_idx, sample_idx in enumerate(sample_indices):

    pred_t = pred_reshaped[sample_idx]   # (ncol, odim)
    true_t = true_reshaped[sample_idx]

    pred_var = pred_t[:, start:end]   # (ncol, lev)
    true_var = true_t[:, start:end]

    # unstandardize
    mean = stats_dict[var_name]["mean"]
    std  = stats_dict[var_name]["std"]

    pred_var = pred_var * std + mean
    true_var = true_var * std + mean

    pred_var = pred_var.cpu().numpy()
    true_var = true_var.cpu().numpy()

    # inverse signed log transform
    if APPLY_LOG_TO_OUTPUTS:
        pred_var = inverse_signed_log_transform(pred_var)
        true_var = inverse_signed_log_transform(true_var)

    # select levels
    lev_ids = [13, 25, 34, 47] #10, 50, 105, 300 hPa

    # spatial plots
    fig, axes = plt.subplots(
        nrows=4, ncols=3,
        figsize=(16, 12),
        subplot_kw={"projection": ccrs.PlateCarree()}
    )

    for i, lev_id in enumerate(lev_ids):

        truth = true_var[:, lev_id]
        pred  = pred_var[:, lev_id]
        error = pred - truth

        # metrics
        corr = np.corrcoef(truth, pred)[0, 1]
        rmse = np.sqrt(np.mean((pred - truth) ** 2))

        # consistent color scale for truth/pred
        vmin = min(truth.min(), pred.min())
        vmax = max(truth.max(), pred.max())

        vmax_err = np.max(np.abs(error))

        # truth 
        sc0 = axes[i, 0].scatter(
            lon, lat, c=truth, s=1,
            vmin=vmin, vmax=vmax,
            transform=ccrs.PlateCarree()
        )
        axes[i, 0].coastlines()
        axes[i, 0].set_title(f"Truth (lev {lev_id})")

        # prediction
        sc1 = axes[i, 1].scatter(
            lon, lat, c=pred, s=1,
            vmin=vmin, vmax=vmax,
            transform=ccrs.PlateCarree()
        )
        axes[i, 1].coastlines()
        axes[i, 1].set_title(f"Prediction (lev {lev_id})")

        # error
        sc2 = axes[i, 2].scatter(
            lon, lat, c=error, s=1,
            vmin=-vmax_err, vmax=vmax_err,
            transform=ccrs.PlateCarree()
        )
        axes[i, 2].coastlines()
        axes[i, 2].set_title(f"Error (lev {lev_id})")
        axes[i, 2].text(
            0.02, 0.98,
            f"Corr: {corr:.3f}\nRMSE: {rmse:.3e}",
            transform=axes[i, 2].transAxes,
            verticalalignment='top',
            fontsize=9,
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none')
        )

        # colorbars
        cbar0 = fig.colorbar(sc0, ax=axes[i, 0], orientation="horizontal", pad=0.05)
        cbar0.ax.locator_params(nbins=6)
        cbar0.update_ticks()
        cbar1 = fig.colorbar(sc1, ax=axes[i, 1], orientation="horizontal", pad=0.05)
        cbar1.ax.locator_params(nbins=6)
        cbar1.update_ticks()
        cbar2 = fig.colorbar(sc2, ax=axes[i, 2], orientation="horizontal", pad=0.05)
        cbar2.ax.locator_params(nbins=6)
        cbar2.update_ticks()

    plt.tight_layout()
    plt.savefig(f"eval/spatial_{var_name}_day{day_idx+1}.png")
    plt.close()

    # area-weighted vertical profile
    mean_true_profile = np.sum(true_var * area_weights[:, None], axis=0)
    mean_pred_profile = np.sum(pred_var * area_weights[:, None], axis=0)

    # mask out levels 0–5 → keep 6+
    mean_true_profile = mean_true_profile[6:]
    mean_pred_profile = mean_pred_profile[6:]

    profiles_true.append(mean_true_profile)
    profiles_pred.append(mean_pred_profile)

# vertical profile plot
fig, axes = plt.subplots(1, 7, figsize=(20, 4), sharey=True)
levels_plot = np.arange(6, levels)

for i in range(7):
    axes[i].plot(levels_plot, profiles_true[i], label="Truth")
    axes[i].plot(levels_plot, profiles_pred[i], label="Prediction")
    axes[i].set_title(f"Day {i+1}")
    axes[i].set_xlabel("Level")
    axes[i].grid()

axes[0].set_ylabel("Tendency")
axes[0].legend()

plt.tight_layout()
plt.savefig(f"eval/vertical_profiles_{var_name}.png")
plt.close()

# ----------------- ZONAL MEAN (LAT vs LEVEL) -----------------

# number of latitude bins
nlat_bins = 64
lat_bins = np.linspace(-90, 90, nlat_bins + 1)
lat_centers = 0.5 * (lat_bins[:-1] + lat_bins[1:])

# precompute latitude bin index (DO THIS ONCE)
lat_idx = np.digitize(lat, lat_bins) - 1

# initialize accumulators
zonal_true = np.zeros((nlat_bins, levels))
zonal_pred = np.zeros((nlat_bins, levels))
counts = np.zeros(nlat_bins)

# ---- ACCUMULATE OVER TIME + SPACE ----
for sample_idx in range(time_steps):

    pred_t = pred_reshaped[sample_idx]
    true_t = true_reshaped[sample_idx]

    pred_var = pred_t[:, start:end]
    true_var = true_t[:, start:end]

    # unstandardize + convert once
    pred_var = (pred_var * std + mean).cpu().numpy()
    true_var = (true_var * std + mean).cpu().numpy()

    for i in range(ncol):
        b = lat_idx[i]
        if b < 0 or b >= nlat_bins:
            continue

        w = area_weights[i]

        # accumulate weighted sums
        zonal_true[b] += true_var[i] * w
        zonal_pred[b] += pred_var[i] * w
        counts[b] += w

# ---- NORMALIZE ----
valid = counts > 0

zonal_true[valid] /= counts[valid, None]
zonal_pred[valid] /= counts[valid, None]

# mask empty bins (IMPORTANT)
zonal_true[~valid] = np.nan
zonal_pred[~valid] = np.nan

# error
zonal_error = zonal_pred - zonal_true

# ----------------- PLOTTING -----------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

# robust color limits (avoid outliers dominating)
#vmin = np.nanpercentile(zonal_true, 1)
#vmax = np.nanpercentile(zonal_true, 99)
vmin = np.nanmin(zonal_true)
vmax = np.nanmax(zonal_true)
vmax_err = np.nanmax(np.abs(zonal_error))

im0 = axes[0].pcolormesh(lat_centers, np.arange(levels), zonal_true.T,
                        vmin=vmin, vmax=vmax, shading='auto')
axes[0].set_title("Truth")
axes[0].set_xlabel("Latitude")
axes[0].set_ylabel("Level")

im1 = axes[1].pcolormesh(lat_centers, np.arange(levels), zonal_pred.T,
                        vmin=vmin, vmax=vmax, shading='auto')
axes[1].set_title("Prediction")
axes[1].set_xlabel("Latitude")

im2 = axes[2].pcolormesh(lat_centers, np.arange(levels), zonal_error.T,
                        vmin=-vmax_err, vmax=vmax_err, shading='auto')
axes[2].set_title("Error")
axes[2].set_xlabel("Latitude")

# invert vertical axis (atmospheric convention)
#for ax in axes:
#    ax.invert_yaxis()

fig.colorbar(im0, ax=axes[0], orientation='vertical')
fig.colorbar(im1, ax=axes[1], orientation='vertical')
fig.colorbar(im2, ax=axes[2], orientation='vertical')

plt.suptitle(f"Zonal Mean (Lat vs Level) - {var_name}")
plt.tight_layout()
plt.savefig(f"eval/zonal_mean_{var_name}.png")
plt.close()

# ----------------- SCATTER -----------------------
#fig, axes = plt.subplots(3, 3, figsize=(20, 12))
#axes = axes.flatten()

#for i in range(num_vars):
#    start = i * levels
#    end = (i+1) * levels
#    var_pred = all_preds[:, start:end].numpy().flatten()
#    var_true = all_trues[:, start:end].numpy().flatten()

#    lim = np.percentile(np.abs(np.concatenate([var_true, var_pred])), 99)
#    #lim = max(abs(var_true).max(), abs(var_pred).max())

#    axes[i].scatter(var_true, var_pred, s=1, alpha=0.1)
#    axes[i].plot([-lim, lim], [-lim, lim], 'r')

#    axes[i].set_xlim(-lim, lim)
#    axes[i].set_ylim(-lim, lim)

#    if i==6 or i==7 or i==8:
#       axes[i].set_xlabel("Truth")
#    if i==0 or i==3 or i==6:
#        axes[i].set_ylabel("Prediction")
#    axes[i].set_title(titles[i])
#    axes[i].grid()

#plt.savefig("eval/scatter.png")
#plt.close()

# ------------- SCATTER DENSITY ----------------
#fig, axes = plt.subplots(3, 3, figsize=(20, 12))
#axes = axes.flatten()

#for i in range(num_vars):

#    start = i * levels
#    end = (i+1) * levels

#    var_pred = all_preds[:, start:end].numpy().flatten()
#    var_true = all_trues[:, start:end].numpy().flatten()

#    lim = np.percentile(np.abs(np.concatenate([var_true, var_pred])), 99)

#    hb = axes[i].hexbin(
#        var_true,
#        var_pred,
#        gridsize=80,
#        cmap="viridis",
#        bins="log"
#    )

#    axes[i].plot([-lim, lim], [-lim, lim], 'r', linewidth=1)

#    axes[i].set_xlim(-lim, lim)
#    axes[i].set_ylim(-lim, lim)

#    if i in [6,7,8]:
#        axes[i].set_xlabel("Truth")

#    if i in [0,3,6]:
#        axes[i].set_ylabel("Prediction")

#    axes[i].set_title(titles[i])
#    axes[i].grid()

#fig.colorbar(hb, ax=axes.tolist(), label="log10(N)")

#plt.savefig("eval/density_scatter.png")
#plt.close()

# ----------------- PDFs -----------------------
#fig, axes = plt.subplots(3, 3, figsize=(20, 12))
#axes = axes.flatten()

#for i in range(num_vars):
#    start = i * levels
#    end = (i+1) * levels
#    var_pred = all_preds[:, start:end].numpy().flatten()
#    var_true = all_trues[:, start:end].numpy().flatten()

#    lo = np.percentile(var_true, 1)
#    hi = np.percentile(var_true, 99)

#    axes[i].hist(var_true, bins=100, range=(lo,hi), density=True, alpha=0.5, label="truth")
#    axes[i].hist(var_pred, bins=100, range=(lo,hi), density=True, alpha=0.5, label="pred")
#    axes[i].legend()
#    axes[i].set_title(titles[i])

#plt.savefig("eval/pdfs.png")
#plt.close()

# ----------------- 2D HISTOGRAMS -----------------
#fig, axes = plt.subplots(3, 3, figsize=(20, 12))
#axes = axes.flatten()

#for i in range(num_vars):
#    start = i * levels
#    end = (i+1) * levels
#    var_pred = all_preds[:, start:end].numpy().flatten()
#    var_true = all_trues[:, start:end].numpy().flatten()

#    im = axes[i].hist2d(var_true, var_pred, bins=50, cmap='plasma')
#    axes[i].set_xlabel("Truth")
#    axes[i].set_ylabel("Predicted")
#    axes[i].set_title(f"Var {i+1}")
#    fig.colorbar(im[3], ax=axes[i])

#plt.tight_layout()
#plt.savefig("eval/histogram_2D_per_var.png")
#plt.close()

print("Evaluation complete.")
