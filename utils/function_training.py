import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from netCDF4 import Dataset
import logging

import xarray as xr
from pt2ts import trace_to_torchscript, script_to_torchscript

logger = logging.getLogger(__name__)

# Helper functions
def masked_mse_loss(pred, target, mask):
    diff2 = (pred - target) ** 2
    masked = diff2 * mask

    denom = mask.sum().clamp(min=1.0)
    return masked.sum() / denom

# For ANNs and ANN+CNNs
def Training_ANN_CNN(
    nepochs,
    model,
    optimizer,
#   loss_fn,
    trainloader,
    testloader,
    stencil,
    bs_train,
    bs_test,
    save,
    file_prefix,
    device,
    init_epoch=1,
    scheduler=None,
):
    # print('Training')
    LOSS_TRAIN = np.zeros((nepochs))
    LOSS_TEST = np.zeros((nepochs))
    GRADIENT_NORM = np.zeros((nepochs))

    logger.info(f"In training loop ...")
    for e, epoch in enumerate(range(init_epoch, init_epoch + nepochs)):
        # --------- training ----------
        model.train()
        trainloss = 0.0
        count = 0.0
        epoch_grad_norm = 0.0
        for i, (inp, out) in enumerate(trainloader):
            # print(i)
            inp = inp.to(device)
            out = out.to(device)
            if stencil == 1:
                S = inp.shape
                inp = inp.reshape(S[0] * S[1], S[2])
                S = out.shape
                out = out.reshape(S[0] * S[1], -1)
            elif stencil > 1:
                S = inp.shape
                inp = inp.reshape(S[0] * S[1], S[2], S[3], S[4])
                S = out.shape
                out = out.reshape(S[0] * S[1], -1)
            pred = model(inp)
            mask = (torch.abs(out) > 1e-12).float()
            loss = masked_mse_loss(pred, out, mask)
#           loss = loss_fn(pred, out)  # loss_fn(pred*fac,out*fac) #+ weight_decay*l2_norm  #/fac) +
            optimizer.zero_grad()  # flush the gradients from the last step and set to zeros, they accumulate otherwise
            # backward propagation
            loss.backward()

            # gradient norm
#           torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # gradient clipping, to prevent large spikes
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            epoch_grad_norm = max(epoch_grad_norm, total_norm)

            # parameter update step
            # print('5')
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            trainloss += loss  #.item()
            count += 1

        GRADIENT_NORM[e] = epoch_grad_norm
        LOSS_TRAIN[e] = trainloss / count

        # --------- testing ------------
        model.eval()
        # print('===== TESTING ============')
        testloss = 0.0
        count = 0.0
        for i, (inp, out) in enumerate(testloader):
            inp = inp.to(device)
            out = out.to(device)
            if stencil == 1:
                S = inp.shape
                inp = inp.reshape(S[0] * S[1], S[2])
                S = out.shape
                out = out.reshape(S[0] * S[1], -1)
            elif stencil > 1:
                S = inp.shape
                inp = inp.reshape(S[0] * S[1], S[2], S[3], S[4])
                S = out.shape
                out = out.reshape(S[0] * S[1], -1)
            pred = model(inp)
            mask = (torch.abs(out) > 1e-12).float()
            loss2 = masked_mse_loss(pred, out, mask)
#           loss2 = loss_fn(pred, out)
            testloss += loss2.item()
            count += 1

        LOSS_TEST[e] = testloss / count

        logger.info(
            f"Epoch {epoch}, {e+1}/{nepochs}, training mseloss: {LOSS_TRAIN[e]:.6f}, testing mseloss: {LOSS_TEST[e]:.6f}, max gradient norm: {GRADIENT_NORM[e]:.6f}"
        )

        # Saving the model at any given epoch
        if save:
            savepath = f"{file_prefix}_train_epoch{epoch}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": "masked_mse_loss",
                    "loss_train": LOSS_TRAIN,
                    "loss_test": LOSS_TEST,
                    "max_gradient_norm": GRADIENT_NORM,
                    "activation": "LeakyRelu()",
                    "scheduler": "CyclicLR",
                    "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                },
                savepath,
            )

    return model, LOSS_TRAIN, LOSS_TEST
