# evaluate_checkpoint.py

import os
import glob
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from datetime import datetime, timedelta

sys.path.append("utils/")
from dataloader_definition import Dataset_ANN_CNN
from model_definition import ZeroClassifier

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- LOAD CHECKPOINT ----------------
fourYears = True

if fourYears:
    ckpt_path = "torch_saved_models/4years/ORO/log_mask/classifier_1x1_global_global_e3sm__train_epoch50.pt"
else:
    ckpt_path = "torch_saved_models/1month_40epochs/classifier_1x1_global_global_e3sm__train_epoch40.pt"
ckpt = torch.load(ckpt_path, map_location="cpu")

print("Loaded checkpoint for epoch:", ckpt["epoch"])
print("Keys:", ckpt.keys())
print("Loss train history length:", len(ckpt["loss_train"]))
print("Loss test history length:", len(ckpt["loss_test"]))

# ---------------- LOAD TEST DATA ----------------
test_files = []

if fourYears:
    idir = '../../files_generation/files_log_mask/ORO/'
    pattern = os.path.join(idir, "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_*.nc")

    for filepath in sorted(glob.glob(pattern)):
        filename = os.path.basename(filepath)
        date_part = filename.split("_")[-1].replace(".nc", "")
        year = int(date_part.split("-")[0])

        if year == 2015:
            test_files.append(filepath)
else:
    start_date = datetime(2012, 1, 1)
    end_date = datetime(2012, 1, 28)
    idir = '../../files_generation/files_no_output_standard/1month/'

    for i in range((end_date - start_date).days + 1):
        date = start_date + timedelta(days=i)
        filename = f"{idir}ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_{date.strftime('%Y-%m-%d')}.nc"

        if i > 20:
            test_files.append(filename)

testset = Dataset_ANN_CNN(
    files=test_files,
    domain="global",
    vertical="global",
    stencil=1,
    manual_shuffle=False
)

testloader = torch.utils.data.DataLoader(
    testset, batch_size=1, shuffle=False, num_workers=4
)

idim = testset.idim
odim = testset.odim
hdim = 4 * idim

# ---------------- RECREATE MODEL ----------------
model = ZeroClassifier(idim=idim, hdim=hdim, odim=odim, dropout=0.1)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device)
model.eval()

# ---------------- EVALUATION ----------------
all_logits = []
all_trues = []

THRESH = 1e-12

with torch.no_grad():
    for inp, out in testloader:
        S = inp.shape

        inp = inp.reshape(S[0]*S[1], S[2]).float().to(device)
        out = out.reshape(S[0]*S[1], -1).float().to(device)

        logits = model(inp)

        all_logits.append(logits.cpu())
        all_trues.append(out.cpu())

all_logits = torch.cat(all_logits)
all_trues = torch.cat(all_trues)

print('all_logits.shape', all_logits.shape)
print('all_trues.shape', all_trues.shape)

# ---------------- CLASSIFICATION ----------------
probs = torch.sigmoid(all_logits)
pred_class = (probs > 0.5).float()

true_class = (torch.abs(all_trues) >= THRESH).float()

# ---------------- CALIBRATION ----------------
#probs_np = probs.numpy().flatten()
#labels_np = true_class.numpy().flatten()

#nbins = 20
#bins = np.linspace(0, 1, nbins + 1)

#prob_true = np.zeros(nbins)
#prob_pred = np.zeros(nbins)

#for i in range(nbins):
#    mask = (probs_np >= bins[i]) & (probs_np < bins[i+1])

#    if np.sum(mask) > 0:
#        prob_true[i] = labels_np[mask].mean()
#        prob_pred[i] = probs_np[mask].mean()
#    else:
#        prob_true[i] = np.nan
#        prob_pred[i] = np.nan

#plt.figure(figsize=(6,6))
#plt.plot([0,1], [0,1], 'k--', label="Perfect calibration")
#plt.plot(prob_pred, prob_true, 'o-', label="Model")

#plt.xlabel("Predicted probability")
#plt.ylabel("True frequency")
#plt.title("Calibration Plot")
#plt.legend()
#plt.grid()
#plt.savefig("eval/calibration_plot.png")

#plt.figure()
#plt.hist(probs_np, bins=50)
#plt.xlabel("Predicted probability")
#plt.ylabel("Count")
#plt.title("Probability Distribution")
#plt.yscale("log")
#plt.savefig("eval/probability_histogram.png")

#plt.close()

# ---------------- METRICS ----------------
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

# ---------------- SPARSITY ----------------
true_zero_frac = (true_class == 0).float().mean().item()
pred_zero_frac = (pred_class == 0).float().mean().item()

print("\n--- Sparsity ---")
print(f"True zero fraction: {true_zero_frac:.4f}")
print(f"Pred zero fraction: {pred_zero_frac:.4f}")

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
if fourYears:
    plt.savefig("eval/4years/ORO/log_mask/loss_curves.png")
else:
    plt.savefig("eval/1month/loss_curves.png")
plt.close()
