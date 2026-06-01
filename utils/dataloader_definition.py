import numpy as np
import xarray as xr
import pandas as pd
import os
import torch
import cftime
import logging

logger = logging.getLogger(__name__)


# Customized Dataloader - good for loading batches from:
# -- carefully designed input files for both single-column and nonlocal global training, and
# -- single point single-column and nonlocal training

# tricks to speed up pytorch dataloading: https://gist.github.com/ZijiaLewisLu/eabdca955110833c0ce984d34eb7ff39
# dask scheduling suggestion: https://discuss.pytorch.org/t/problems-using-dataloader-for-dask-xarray-netcdf-data/108270
# dask.config.set(scheduler='synchronous')
# ===================================================================================


# Dataloader for native training and transfer learning of single column ANNs and nonlocal ANN+CNN models both in the troposphere and the stratosphere
class Dataset_ANN_CNN(torch.utils.data.Dataset):
    """
    Dataset for data shaped as:
        Input  : (time, idim, ncol)
        Output : (time, odim, ncol)

    Returns per sample (one time step):
        I : (ncol, idim)
    """

    def __init__(self, files, domain, vertical, stencil, manual_shuffle, split=None):
        # super().__init__()
        _files = sorted(files)

        # this concatenates all the files into a single index
        # chunk={"time":1} works the fastest
        ds: xr.Dataset = xr.open_mfdataset(
            paths=_files, chunks={"time": 1}, combine="nested", concat_dim="time")

        if split is not None:
            if split == "train":
                train_end = cftime.DatetimeNoLeap(2012, 1, 1)
                ds = ds.sel(time=ds.time < train_end)
            elif split == "valid":
                valid_start = cftime.DatetimeNoLeap(2012, 1, 1)
                valid_end   = cftime.DatetimeNoLeap(2013, 1, 1)
                ds = ds.sel(
                    time=(
                        (ds.time >= valid_start)
                        &
                        (ds.time < valid_end)
                    )
                )
            elif split == "test":
                test_start = cftime.DatetimeNoLeap(2013, 1, 1)
                test_end   = cftime.DatetimeNoLeap(2014, 1, 1)
                ds = ds.sel(
                    time=(
                        (ds.time >= test_start)
                        &
                        (ds.time < test_end)
                    )
                )
            else:
                raise ValueError(
                    f"Unknown split: {split}"
                )

            t0 = ds.time.values[0]
            t1 = ds.time.values[-1]

            msg = (f"\n[{split.upper()}] "
            f"data spans "
            f"{t0.year:04d}-{t0.month:02d}-{t0.day:02d}"
            f" -> "
            f"{t1.year:04d}-{t1.month:02d}-{t1.day:02d}")

            if split == "test":
                print(msg)
            else:
                logger.info(msg)

        self.ds = ds

        # dimensions
        self.inp = self.ds["features"]
        self.out = self.ds["output"]
        self.nt = self.ds.sizes["time"]
        self.idim = self.ds.sizes["idim"]
        self.odim = self.ds.sizes["odim"]
        self.ncol = self.ds.sizes["ncol"]

        # self.bs = batch_size
        self.domain = domain  # acceptable values: singlepoint, regional, global
        self.vertical = vertical
        self.stencil = stencil  # for nonlocal training
        self.fac = int(self.stencil / 2.0)
        self.manual_shuffle = manual_shuffle

        if self.vertical == "global":
            self.v = np.arange(self.idim)
            self.w = np.arange(self.odim)

#        self.ncol_chunk = 1024

        # create permutations
        if self.manual_shuffle:
            self.seed = 51
            self.tperm = np.random.RandomState(seed=self.seed).permutation(np.arange(0, self.nt))

    def __len__(self):
        if self.domain == "singlepoint":
            return self.nt
        else:
            return self.nt

#    def __len__(self):
#        return self.nt * (self.ncol // self.ncol_chunk)

#    def __len__(self):
#        return self.nt * self.ncol

    def __getitem__(self, ind):
        if self.manual_shuffle:
            it = self.tperm[ind]
        else:
            it = ind

        if self.domain == "global":
            if self.stencil == 1:
                I = torch.from_numpy(self.inp[it, self.v, :].data.compute()).float()
                O = torch.from_numpy(self.out[it, self.w, :].data.compute()).float()

                # We want samples along ncol dimension
                # So transpose to (ncol, channels)
                I = I.permute(1, 0)   # (ncol, idim)
                O = O.permute(1, 0)   # (ncol, odim)

                return I, O

            else:
                # (time x pressure x ncol x st x st)
                # convolution layer will be applied on the last two dimensions
                I = torch.from_numpy(self.inp[it, self.v, :, :, :].data.compute())
                O = torch.squeeze(
                    torch.from_numpy(self.out[it, self.w, :, self.fac, self.fac].data.compute())
                )
                # first reduce to a 4D tensor by vectorising to (time*ncol x pressure x st x st) shape
                I = I.permute(1, 0, 2, 3)   # (ncol, pressure, st, st)
                O = O.permute(1, 0)         # (ncol, odim)

                return I, O

#    def __getitem__(self, ind):
#        # which time step and which chunk
#        time_idx = ind // (self.ncol // self.ncol_chunk)
#        chunk_idx = ind % (self.ncol // self.ncol_chunk)
#
#        I_full = self.inp[time_idx, self.v, :].data.compute()  # (ncol, idim)
#        O_full = self.out[time_idx, self.w, :].data.compute()  # (ncol, odim)
#
#        start = chunk_idx * self.ncol_chunk
#        end = start + self.ncol_chunk
#
#        I_chunk = torch.from_numpy(I_full[start:end, :])  # (ncol_chunk, idim)
#        O_chunk = torch.from_numpy(O_full[start:end, :])  # (ncol_chunk, odim)
#
#     return I_chunk, O_chunk

#    def __getitem__(self, ind):
#        time_idx = ind // self.ncol
#        col_idx = ind % self.ncol
#
#        I = torch.from_numpy(self.inp[time_idx, :, col_idx].data.compute())  # (idim,)
#        O = torch.from_numpy(self.out[time_idx, :, col_idx].data.compute())  # (odim,)
#
#        return I, O

    def refresh_index(self):
        self.index = 1
        return True

    def return_ds(self):
        return self.ds
