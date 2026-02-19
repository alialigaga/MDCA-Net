from typing import Any, Optional
import os

os.environ["CUDA_VISIBLE_DEVICES"] = '3'
import torch
import numpy as np

import warnings
import pytorch_lightning as pl
import torch.nn as nn
from pytorch_lightning.utilities.types import STEP_OUTPUT, EVAL_DATALOADERS
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, EarlyStopping
from utils.metrics import Evaluator
# from dataloaders.datasets.pldataset import CTDataModule
from torch.utils.data import Dataset, DataLoader
from dataloaders.datasets.ctdataset import CTDataSet
from models.proposedV8 import proposedV8 as seg
from torch.optim import lr_scheduler

warnings.filterwarnings('ignore')


class mymodel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.batch_size = 16
        self.model_name = 'proposedv8'
        self.save_txt = '../output/proposedv8/test03/txtfile/'
        if not os.path.exists(self.save_txt):
            os.makedirs(self.save_txt)
        self.model = seg()
        # self.model.load_from(path='swin_tiny_patch4_window7_224.pth')
        self.train_step_loss = []
        self.val_step_loss = []
        self.criterion = nn.BCEWithLogitsLoss()
        # Define Evaluator 评估
        self.evaluator = Evaluator(2)  # 2表示两个类别 前景和背景

    def forward(self, x):
        out = self.model(x)
        return out

    def training_step(self, batch, batch_idx):
        pred, target = batch[0], batch[1]
        pred = self.forward(pred)
        loss = self.criterion(pred, target)
        self.log('train loss', loss, on_epoch=True, on_step=False, prog_bar=False, logger=True)
        self.train_step_loss.append(loss)
        return loss

    def validation_step(self, batch, batch_idx):
        self.evaluator.reset()
        pred, target = batch[0], batch[1]
        pred = self.forward(pred)
        loss = self.criterion(pred, target)
        target = target.data.cpu().numpy()
        # target = target[:, 0, :, :]  # 去掉一个维度
        target = np.argmax(target, axis=1)  # 每一行最da值的索引
        pred = pred.data.cpu().numpy()
        pred = np.argmax(pred, axis=1)  # 每一行最小值的索引
        self.evaluator.add_batch(target, pred)
        self.log('val loss', loss, on_epoch=True, on_step=False, prog_bar=False, logger=True)
        self.val_step_loss.append(loss)
        return loss

    # def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0) -> Any:
    #     pred, target = batch[0], batch[1]
    #     pred = self.forward(pred)

    def configure_optimizers(self):
        optim = torch.optim.Adam(self.parameters(), lr=0.01)
        self.scheduler = lr_scheduler.ReduceLROnPlateau(optim, mode='min', factor=0.1, patience=5)
        return optim

    def setup(self, stage: str):
        self.train_set = CTDataSet(split='train1600')
        self.val_set = CTDataSet(split='val400')
        # self.predict_set=CTDataSet(split='predict224')

    def train_dataloader(self):
        return DataLoader(self.train_set, batch_size=self.batch_size, drop_last=True, pin_memory=True,
                          shuffle=True, num_workers=30)

    def val_dataloader(self):
        return DataLoader(self.val_set, batch_size=self.batch_size, drop_last=True, pin_memory=True,
                          shuffle=True, num_workers=30)
    # def predict_dataloader(self):
    #     return DataLoader(self.predict_set, batch_size=self.batch_size, drop_last=False, pin_memory=True,
    #                       shuffle=True, num_workers=30)


class MyCallback(Callback):
    def __init__(self):
        self.train_loss_list = []
        self.val_loss_list = []
        self.acc_list = []
        self.mIoU_list = []
        self.best_score = 0.0
        self.val_miou = 0

    def on_train_epoch_end(self, trainer, pl_module):
        # do something with all training_step outputs, for example:
        epoch_mean = torch.stack(pl_module.train_step_loss).mean()
        pl_module.log("training_epoch_mean", epoch_mean)
        # print(f'train loss: {epoch_mean}')
        epoch_mean = epoch_mean.cpu().detach().numpy()
        self.train_loss_list.append(epoch_mean)
        np.savetxt(pl_module.save_txt + pl_module.model_name + 'trainloss.txt', self.train_loss_list)
        pl_module.scheduler.step(self.val_miou)
        # free up the memory
        pl_module.train_step_loss.clear()

    def on_validation_epoch_end(self, trainer, pl_module):
        epoch_mean = torch.stack(pl_module.val_step_loss).mean()
        # Fast test during the training
        Acc = pl_module.evaluator.Pixel_Accuracy()  # 准确率
        mIoU = pl_module.evaluator.Mean_Intersection_over_Union()  # 平均交并比
        self.val_miou = mIoU
        epoch_mean = epoch_mean.cpu().detach().numpy()
        self.val_loss_list.append(epoch_mean)
        self.acc_list.append(Acc)
        self.mIoU_list.append(mIoU)
        pl_module.log('val miou', mIoU, on_epoch=True, on_step=False, prog_bar=True, logger=True)
        np.savetxt(pl_module.save_txt + '{}_Acc_list.txt'.format(pl_module.model_name), self.acc_list)
        np.savetxt(pl_module.save_txt + '{}_mIoU_list.txt'.format(pl_module.model_name), self.mIoU_list)
        np.savetxt(pl_module.save_txt + pl_module.model_name + 'valloss.txt', self.val_loss_list)
        # np.savetxt(trainer.default_root_dir + pl_module.model_name + 'valloss.txt', self.val_loss_list)
        new_pred = mIoU
        if new_pred > self.best_score:
            self.best_score = new_pred
            trainer.save_checkpoint(trainer.default_root_dir + "/ckpts/miou_best_model.ckpt")
        # free up the memory
        pl_module.val_step_loss.clear()


pl.seed_everything(1)
model = mymodel()
# data_module = CTDataModule(batch_size=16)
checkpoint_callback = ModelCheckpoint(
    dirpath="../output/proposedv8/test03/ckpts",
    filename='proposedv8-img2k-ep200'
)
early_stopping = EarlyStopping(
    monitor='val miou',  # 监控验证损失
    min_delta=0.0001,  # 损失函数减少的最小值（可选）
    patience=5,  # 在提前停止前耐心等待的epoch数
    mode='max',
    verbose=True  # 是否在终端显示提前停止信息
)
callbacks = [checkpoint_callback, MyCallback()]

# device=torch.device('cuda:3')
# torch.cuda.set_device(device)
trainer = pl.Trainer(
    max_epochs=200,
    devices="auto",
    accelerator="cuda",
    sync_batchnorm=True,
    use_distributed_sampler=True,
    default_root_dir="../output/proposedv8/test03/",
    callbacks=callbacks,

)
trainer.fit(model=model)
