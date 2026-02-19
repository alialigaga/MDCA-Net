import os
from PIL import Image
import numpy as np

from utils.mypath import Path
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from utils import transforms_bh as T
from utils.onehot import onehot


class CTDataSet(Dataset):
    NUM_CLASSES = 2

    def __init__(self, base_dir="/data3/pakho/AllCTImage/", split='train'):
        super(CTDataSet, self).__init__()
        self._base_dir = base_dir
        self._image_dir = os.path.join(base_dir, 'AllJPG')
        self._cat_dir = os.path.join(base_dir, 'AllLabel')

        if isinstance(split, str):
            self.split = [split]
        else:
            split.sort()
            self.split = split

        _split_dir = '/data3/pakho/boshi/cnncode/dataloaders/datasplit/'

        self.im_ids = []
        self.images = []
        self.categories = []
        self.imageName = []

        for splt in self.split:
            with open((os.path.join(_split_dir, splt + '.txt')), 'r') as f:
                lines = f.read().splitlines()
            for ii, line in enumerate(lines):
                _image = os.path.join(self._image_dir, line + '.jpg')
                _cat = os.path.join(self._cat_dir, line + '.png')

                assert os.path.isfile(_image)
                assert os.path.isfile(_cat)
                self.im_ids.append(line)
                self.images.append(_image)
                self.categories.append(_cat)
        assert (len(self.images) == len(self.categories))

    def __getitem__(self, index):
        _img = Image.open(self.images[index]).convert('RGB')
        _imageName = self.im_ids[index]
        _target = Image.open(self.categories[index]).convert('L')
        mask = np.array(_target) // 128
        mask = onehot(mask, 2)
        mask = mask.astype('uint8')
        mask = Image.fromarray(mask)
        # sample = {'image': _img, 'label': _target, 'imageName': _imageName}
        for split in self.split:
            if split == 'train3200':
                return self.transform_tr(_img, mask)
            elif split == 'val800':
                return self.transform_val(_img, mask)
            if split == 'train1600':
                return self.transform_tr(_img, mask)
            elif split == 'val400':
                return self.transform_val(_img, mask)
            elif split == 'predict224':
                return self.transform_pred(_img, mask)
            if split == 'train80':
                return self.transform_tr(_img, mask)
            elif split == 'val20':
                return self.transform_val(_img, mask)

    def __len__(self):
        return len(self.images)

    def transform_tr(self, _img, _target):
        hflip_prob = 0.5
        vflip_prob = 0.5
        composed_transforms = T.Compose([
            T.RandomHorizontalFlip(hflip_prob),
            T.RandomVerticalFlip(vflip_prob),
            T.RandomCrop(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        return composed_transforms(_img, _target)

    def transform_val(self, _img, _target):
        composed_transforms = T.Compose([
            T.RandomCrop(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        return composed_transforms(_img, _target)

    def transform_pred(self, _img, _target):
        composed_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        return composed_transforms(_img), _target

    def __str__(self):
        return 'pf(split=' + str(self.split) + ')'
