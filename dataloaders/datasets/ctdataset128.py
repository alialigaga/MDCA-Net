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
    def __init__(self, base_dir="/data3/pakho/Alllatentphy/", split='train'):
        super(CTDataSet, self).__init__()
        self._base_dir = base_dir
        self._image_dir = os.path.join(base_dir, 'AllJPG')
        self._cat_dir = os.path.join(base_dir, 'AllLabel')
        
        if isinstance(split, str):
            self.split = [split]
        else:
            split.sort()
            self.split = split
        
        self.im_ids = []
        self.images = []
        self.categories = []
        
        # 直接读取文件夹中的所有图片
        if os.path.exists(self._image_dir):
            # 获取所有 jpg 文件
            all_images = [f for f in os.listdir(self._image_dir) if f.endswith('.jpg')]
            all_images.sort()  # 排序保证一致性
            
            for img_file in all_images:
                # 获取文件名（不含扩展名）
                img_name = os.path.splitext(img_file)[0]
                
                _image = os.path.join(self._image_dir, img_file)
                _cat = os.path.join(self._cat_dir, img_name + '.png')
                
                # 检查对应的标签文件是否存在
                if os.path.isfile(_image) and os.path.isfile(_cat):
                    self.im_ids.append(img_name)
                    self.images.append(_image)
                    self.categories.append(_cat)
        
        assert len(self.images) > 0, f"No images found in {self._image_dir}"
        assert (len(self.images) == len(self.categories))
        print(f"Loaded {len(self.images)} image-label pairs from {self._image_dir}")
    
    def __getitem__(self, index):
        _img = Image.open(self.images[index]).convert('RGB')
        _imageName = self.im_ids[index]
        _target = Image.open(self.categories[index]).convert('L')
        
        # 先 resize 图像和标签
        _img = _img.resize((128, 128), Image.BILINEAR)
        _target = _target.resize((128, 128), Image.NEAREST)
        
        mask = np.array(_target) // 128
        mask = onehot(mask, 2)
        mask = mask.astype('uint8')
        mask = Image.fromarray(mask)
        
        for split in self.split:
            if split in ['train3200', 'train1600', 'train80', 'train']:
                return self.transform_tr(_img, mask)
            elif split in ['val800', 'val400', 'val20', 'val']:
                return self.transform_val(_img, mask)
            elif split in ['predict224', 'predict']:
                return self.transform_pred(_img, mask)
        
        # 默认使用训练变换
        return self.transform_tr(_img, mask)
    
    def __len__(self):
        return len(self.images)
    
    def transform_tr(self, _img, _target):
        hflip_prob = 0.5
        vflip_prob = 0.5
        composed_transforms = T.Compose([
            T.RandomHorizontalFlip(hflip_prob),
            T.RandomVerticalFlip(vflip_prob),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        return composed_transforms(_img, _target)
    
    def transform_val(self, _img, _target):
        composed_transforms = T.Compose([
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
