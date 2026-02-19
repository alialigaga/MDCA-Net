import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities.types import TRAIN_DATALOADERS
from torch.utils.data import Dataset, DataLoader
from dataloaders.datasets.ctdataset import CTDataSet

from utils import transforms_bh as T


class CTDataModule(pl.LightningDataModule):

    def __init__(self, batch_size=16):
        super().__init__()
        self.batch_size = batch_size

    def setup(self, stage: str):
        self.train_set = CTDataSet(split='train1600')
        self.val_set = CTDataSet(split='val400')

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, drop_last=True, pin_memory=True,
                          shuffle=True, num_workers=30)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, drop_last=True, pin_memory=True,
                          shuffle=True, num_workers=30)
