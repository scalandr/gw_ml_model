import sys
import os
import glob
import math
import numpy as np
from datetime import datetime, timedelta

# ----------------------------------------------------------
from time import time as time2
import xarray as xr

# ----------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------
import logging
import argparse
from pathlib import Path

# ------------ for data parallelism --------------------------
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim

# -----------------------------------------------------------
from collections import OrderedDict
import pandas as pd

# -----------------------------------------------------------
sys.path.append("utils/")
from dataloader_definition import Dataset_ANN_CNN
from model_definition import ZeroClassifier
from function_training import Training_classifier_only

torch.set_printoptions(edgeitems=2)
torch.manual_seed(123)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# argument parser
parser = argparse.ArgumentParser()
parser.add_argument(
    "-M",
    "--model",
    choices=["ann", "attention"],
    default="ann",
    help="Model to be trained",
)
parser.add_argument(
    "-d",
    "--horizontal",
    choices=["global"],
    default="global",
    help="Horizontal domain for training",
)
parser.add_argument(
    "-v",
    "--vertical",
    choices=["global", "stratosphere_update"],
    default="global",
    help="Vertical domain for training",
)
parser.add_argument(
    "-s", "--stencil", type=int, choices=[1, 3, 5], default=1, help="Horizontal stencil for the NN"
)
parser.add_argument(
    "-i", "--input_dir", default=Path.cwd(), help="Input directory with training data", type=Path
)
parser.add_argument(
    "-o",
    "--output_dir",
    default=Path.cwd(),
    help="Output directory to store checkpoints",
    type=Path,
)
args = parser.parse_args()
# print parsed args
print(f"model={args.model}")
print(f"horizontal={args.horizontal}")
print(f"vertical={args.vertical}")
print(f"stencil={args.stencil}")
print(f"input_dir={args.input_dir}")
print(f"output_dir={args.output_dir}")

model = args.model
# PARAMETERS AND HYPERPARAMETERS
restart = False
ablation = False
init_epoch = 1  # where to resume. Should have checkpoint saved for init_epoch-1. 1 for fresh runs.
nepochs = 50 if model == "ann" else 150
# ----------------------
domain = args.horizontal  # global' # 'regional'
vertical = args.vertical  #'global' # or 'stratosphere_only' or 'stratosphere_update'
# ----------------------
stencil = args.stencil  # stencil size
# ----- model sanity check ----------
if model == "attention" and stencil > 1:
    raise ValueError(
        "The selected model is Attention UNet but stencil > 1 is only allowed for ANNs."
    )
if stencil % 2 == 0:
    raise ValueError("Stencil must be odd.")
# ----------------------
lr_min = 1e-4
lr_max = 5e-4
# ----------------------
if stencil == 1:
    bs_train = 1 #40
    bs_test = bs_train
else:
    bs_train = 20
    bs_test = bs_train
dropout = 0.1


if not ablation:
    log_filename = f"./{model}_{stencil}x{stencil}_{domain}_{vertical}_epoch_{init_epoch}_to_{init_epoch+nepochs-1}_6years_FRT_per_level.txt"
else:
    log_filename = f"./{model}_{stencil}x{stencil}_{domain}_{vertical}_epoch_{init_epoch}_to_{init_epoch+nepochs-1}_ABLATION_10hiddenlayers.txt"
logger = logging.getLogger(__name__)
logging.basicConfig(
    filename=log_filename, level=logging.INFO
)  # must specify logging.INFO, otherwise will only output for level WARNINGS and above


if device != "cpu":
    ngpus = torch.cuda.device_count()
    logger.info(f"NGPUS = {ngpus}")

if model == "ann":
    logger.info(
        f"Training the classification only, {domain} horizontal and {vertical} vertical model with learning rates {lr_min}, and dropout={dropout}.\n"
    )
elif model == "attention":
    logger.info(
        f"Training the Attention UNet, {domain} horizontal and {vertical} vertical model with min-max learning rates {lr_min} to {lr_max} for a CyclicLR, and dropout={dropout}.\n"
    )

idir = str(args.input_dir) + "/"
odir = str(args.output_dir) + "/"

train_files = []
test_files = []

pattern = os.path.join(idir, "ml_training_dataset_F20TR.ne30pg2_r05_IcoswISC30E3r5_*.nc")

for filepath in sorted(glob.glob(pattern)):
    filename = os.path.basename(filepath)

    # extract year from filename
    # format: ..._YYYY-MM-DD-XXXXX.nc
    date_part = filename.split("_")[-1].replace(".nc", "")
    year = int(date_part.split("-")[0])

    if year in [2008, 2009, 2010, 2011]:
        train_files.append(filepath)
    if year in [2011, 2012]:
        test_files.append(filepath)

#logger.info(f"Training files (2008–2011): {train_files}")
#logger.info(f"Testing files (2012): {test_files}")

#logger.info("Defined input files")
#logger.info(f"Testing on year 2012: {test_files}")
logger.info(f"Model = {model}")
logger.info(f"train batch size = {bs_train}")
logger.info(f"validation batch size = {bs_test}")

if model == "ann":
    trainset = Dataset_ANN_CNN(
        files=train_files,
        domain=domain,
        vertical=vertical,
        stencil=stencil,
        manual_shuffle=False,
        split="train",
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=bs_train, drop_last=False, shuffle=False, num_workers=4
    )  # , persistent_workers=True)
    testset = Dataset_ANN_CNN(
        files=test_files,
        domain=domain,
        vertical=vertical,
        stencil=stencil,
        manual_shuffle=False,
        split="valid",
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=bs_test, drop_last=False, shuffle=False, num_workers=4
    )

    idim = trainset.idim
    odim = trainset.odim
    hdim = 4 * idim
    logger.info(f"Input dim: {idim}, hidden dim: {hdim}, output dim: {odim}")

    if not ablation:
        model = ZeroClassifier(idim=idim, hdim=hdim, odim=odim, dropout=dropout)
    else:
        model = ANN_CNN10(
            idim=idim, odim=odim, hdim=hdim, dropout=dropout, stencil=trainset.stencil
        )
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    #scheduler = torch.optim.lr_scheduler.CyclicLR(
    #    optimizer,
    #    base_lr=lr_min,
    #    max_lr=lr_max,
    #    step_size_up=50,
    #    step_size_down=50,
    #    cycle_momentum=False,
    #)
    scheduler = None
    #loss_fn = nn.MSELoss()
    logger.info(
        f"model created. \n --- model size: {model.totalsize():.2f} MBs,\n --- Num params: {model.totalparams()/10**6:.3f} mil. "
    )

    if not ablation:
        file_prefix = (
            odir + f"classifier_{stencil}x{stencil}_{domain}_{vertical}_e3sm_"
        )
    else:
        file_prefix = (
            odir
            + f"{vertical}/ann_{stencil}x{stencil}_{domain}_{vertical}_era5_ABLATION_10hiddenlayers_"
        )
    if restart:
        # load checkpoint before resuming training
        PATH = f"{file_prefix}_train_epoch{init_epoch-1}.pt"
        checkpoint = torch.load(PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint and scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    logger.info("Starting training ...")
    # Training loop
    model, loss_train, loss_test = Training_classifier_only(
        nepochs=nepochs,
        init_epoch=init_epoch,
        model=model,
        optimizer=optimizer,
        #loss_fn=loss_fn,
        trainloader=trainloader,
        testloader=testloader,
        stencil=trainset.stencil,
        bs_train=bs_train,
        bs_test=bs_test,
        save=True,
        file_prefix=file_prefix,
        scheduler=scheduler,
        device=device,
    )

logger.info("Model training complete")
