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


# For ANNs and ANN+CNNs
def Training_ANN_CNN(
    nepochs,
    model,
    optimizer,
    loss_fn,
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
            loss = loss_fn(pred, out)  # loss_fn(pred*fac,out*fac) #+ weight_decay*l2_norm  #/fac) +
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
            trainloss += loss  # .item()#.item()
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
            loss2 = loss_fn(pred, out)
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
                    "loss": loss_fn,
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


def Training_ANN_CNN_with_classifier(
    nepochs,
    model,
    optimizer,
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

    # determining pos_weight for classifier loss function
    zeros_per_dim = 0
    nonzeros_per_dim = 0

    for inp, out in trainloader:
        S = out.shape
        out = out.reshape(S[0]*S[1], -1)  # (N, odim)
        mask = (out != 0)
        #mask = (torch.abs(out) >= 1e-8)
        zeros_per_dim += (~mask).sum(dim=0)
        nonzeros_per_dim += mask.sum(dim=0)

    pos_weight = zeros_per_dim / nonzeros_per_dim.clamp(min=1)
    pos_weight = pos_weight.to(device)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    #pos_weight = torch.tensor([0.85 / 0.15]).to(device)
    #bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    #mse_loss = nn.MSELoss()

    # initializing train and test losses
    LOSS_TRAIN = np.zeros(nepochs)
    LOSS_TEST = np.zeros(nepochs)

    LOSS_TRAIN_CLS = np.zeros(nepochs)
    LOSS_TRAIN_REG = np.zeros(nepochs)

    LOSS_TEST_CLS = np.zeros(nepochs)
    LOSS_TEST_REG = np.zeros(nepochs)

    # loop over epochs
    logger.info(f"In training loop ...")
    for e, epoch in enumerate(range(init_epoch, init_epoch + nepochs)):

        # ================= TRAIN =================
        model.train()
        trainloss = 0.0
        trainloss_cls = 0.0
        trainloss_reg = 0.0
        count = 0

        for inp, out in trainloader:

            inp = inp.to(device)
            out = out.to(device)

            # reshape
            S = inp.shape
            inp = inp.reshape(S[0]*S[1], S[2])
            S = out.shape
            out = out.reshape(S[0]*S[1], -1)

            # ---------------------------
            # CREATE ZERO MASK
            # ---------------------------
            # mask per grid point
            nonzero_mask = (out != 0).float()
            #THRESH = 1e-8 #1e-12
            #nonzero_mask = (torch.abs(out) >= THRESH).float()

            # ---------------------------
            # FORWARD
            # ---------------------------
            logits, pred = model(inp)

            # DEBUG (add temporarily)
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                print("mean prob:", probs.mean().item())
                print("predicted nonzero fraction:", (probs > 0.5).float().mean().item())
                print("true nonzero fraction:", nonzero_mask.mean().item())

            # ---------------------------
            # LOSSES
            # ---------------------------
            # classifier
            loss_cls = bce_loss(logits, nonzero_mask)

            # regression (only for non-zero values)
            loss_reg = ((pred - out)**2 * nonzero_mask).sum() / (nonzero_mask.sum() + 1e-8)
            #if nonzero_mask.sum() > 0:
            #    pred_nz = pred[nonzero_mask.squeeze() == 1]
            #    out_nz  = out[nonzero_mask.squeeze() == 1]
            #    loss_reg = mse_loss(pred_nz, out_nz)
            #else:
            #    loss_reg = torch.tensor(0.0, device=device)

            # combine losses
            loss = loss_cls + loss_reg
            #loss = 0.01 * loss_cls + loss_reg

            # ---------------------------
            # BACKPROP
            # ---------------------------
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            trainloss_cls += loss_cls.item()
            trainloss_reg += loss_reg.item()
            trainloss += loss.item()
            count += 1

        LOSS_TRAIN_CLS[e] = trainloss_cls / count
        LOSS_TRAIN_REG[e] = trainloss_reg / count
        LOSS_TRAIN[e] = trainloss / count

        # ================= TEST =================
        model.eval()
        testloss = 0.0
        testloss_cls = 0.0
        testloss_reg = 0.0
        count = 0

        with torch.no_grad():
            for inp, out in testloader:

                inp = inp.to(device)
                out = out.to(device)

                S = inp.shape
                inp = inp.reshape(S[0]*S[1], S[2])
                S = out.shape
                out = out.reshape(S[0]*S[1], -1)

                nonzero_mask = (out != 0).float()
                #THRESH = 1e-8 #1e-12
                #nonzero_mask = (torch.abs(out) >= THRESH).float()

                logits, pred = model(inp)

                loss2_cls = bce_loss(logits, nonzero_mask)

                loss2_reg = ((pred - out)**2 * nonzero_mask).sum() / (nonzero_mask.sum() + 1e-8)
                #if nonzero_mask.sum() > 0:
                #    pred_nz = pred[nonzero_mask.squeeze() == 1]
                #    out_nz  = out[nonzero_mask.squeeze() == 1]
                #    loss2_reg = mse_loss(pred_nz, out_nz)
                #else:
                #    loss2_reg = torch.tensor(0.0, device=device)

                loss2 = loss2_cls + loss2_reg
                #loss2 = 0.01 * loss2_cls + loss2_reg

                testloss_cls += loss2_cls.item()
                testloss_reg += loss2_reg.item()
                testloss += loss2.item()
                count += 1

        LOSS_TEST_CLS[e] = testloss_cls / count
        LOSS_TEST_REG[e] = testloss_reg / count
        LOSS_TEST[e] = testloss / count

        logger.info(
            f"Epoch {epoch}, {e+1}/{nepochs} | "
            f"Train: total={LOSS_TRAIN[e]:.6f}, cls={LOSS_TRAIN_CLS[e]:.6f}, reg={LOSS_TRAIN_REG[e]:.6f} | "
            f"Test: total={LOSS_TEST[e]:.6f}, cls={LOSS_TEST_CLS[e]:.6f}, reg={LOSS_TEST_REG[e]:.6f}"
        )

        # save
        if save:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_train": LOSS_TRAIN,
                "loss_test": LOSS_TEST,
                "loss_train_cls": LOSS_TRAIN_CLS,
                "loss_train_reg": LOSS_TRAIN_REG,
                "loss_test_cls": LOSS_TEST_CLS,
                "loss_test_reg": LOSS_TEST_REG,
            }, f"{file_prefix}_train_epoch{epoch}.pt")

    return model, LOSS_TRAIN, LOSS_TEST


def Training_classifier_only(
    nepochs,
    model,
    optimizer,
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

    # ---------------------------
    # Compute pos_weight for BCE
    # ---------------------------
    zeros_per_dim = 0
    nonzeros_per_dim = 0

    for inp, out in trainloader:
        S = out.shape
        out = out.reshape(S[0]*S[1], -1)
        mask = (torch.abs(out) >= 1e-12)

        zeros_per_dim += (~mask).sum(dim=0)
        nonzeros_per_dim += mask.sum(dim=0)

    pos_weight = zeros_per_dim / nonzeros_per_dim.clamp(min=1)
    pos_weight = pos_weight.to(device)

    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ---------------------------
    # Loss storage
    # ---------------------------
    LOSS_TRAIN = np.zeros(nepochs)
    LOSS_TEST = np.zeros(nepochs)

    logger.info(f"In training loop (classification only)...")

    for e, epoch in enumerate(range(init_epoch, init_epoch + nepochs)):

        # ================= TRAIN =================
        model.train()
        trainloss = 0.0
        count = 0

        for inp, out in trainloader:

            inp = inp.to(device)
            out = out.to(device)

            # reshape
            S = inp.shape
            inp = inp.reshape(S[0]*S[1], S[2])

            S = out.shape
            out = out.reshape(S[0]*S[1], -1)

            # ---------------------------
            # Create binary target
            # ---------------------------
            THRESH = 1e-12
            nonzero_mask = (torch.abs(out) >= THRESH).float()

            # ---------------------------
            # Forward
            # ---------------------------
            logits = model(inp)  # model should return logits only

            # ---------------------------
            # Classification loss ONLY
            # ---------------------------
            loss = bce_loss(logits, nonzero_mask)

            # ---------------------------
            # Backprop
            # ---------------------------
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            trainloss += loss.item()
            count += 1

        LOSS_TRAIN[e] = trainloss / count

        # ================= TEST =================
        model.eval()
        testloss = 0.0
        count = 0

        with torch.no_grad():
            for inp, out in testloader:

                inp = inp.to(device)
                out = out.to(device)

                S = inp.shape
                inp = inp.reshape(S[0]*S[1], S[2])

                S = out.shape
                out = out.reshape(S[0]*S[1], -1)

                THRESH = 1e-12
                nonzero_mask = (torch.abs(out) >= THRESH).float()

                logits = model(inp)

                loss = bce_loss(logits, nonzero_mask)

                testloss += loss.item()
                count += 1

        LOSS_TEST[e] = testloss / count

        logger.info(
            f"Epoch {epoch}, {e+1}/{nepochs} | "
            f"Train loss={LOSS_TRAIN[e]:.6f} | "
            f"Test loss={LOSS_TEST[e]:.6f}"
        )

        # ---------------------------
        # Save
        # ---------------------------
        if save:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_train": LOSS_TRAIN,
                "loss_test": LOSS_TEST,
            }, f"{file_prefix}_train_epoch{epoch}.pt")

    return model, LOSS_TRAIN, LOSS_TEST
