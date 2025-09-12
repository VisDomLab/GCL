from __future__ import print_function, division
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from mypath import Path
from glob import glob
import random


class FundusSegmentation(Dataset):
    """
    Fundus segmentation dataset
    including 5 domain dataset
    one for test others for training
    """

    def __init__(self,
                 base_dir=Path.db_root_dir('fundus'),
                 dataset='refuge',
                 split='train',
                 testid=None,
                 transform=None
                 ):
        """
        :param base_dir: path to VOC dataset directory
        :param split: train/val
        :param transform: transform to apply
        """
        # super().__init__()
        self._base_dir = base_dir
        self.image_list = []
        self.split = split

        self.image_pool = []
        self.label_pool = []
        self.img_name_pool = []

        self._image_dir = os.path.join(self._base_dir, dataset, split, 'image')
        print(self._image_dir)
        imagelist = glob(self._image_dir + "/*.png")
        for image_path in imagelist:
            gt_path = image_path.replace('image', 'mask')
            self.image_list.append({'image': image_path, 'label': gt_path, 'id': testid})

        self.transform = transform
        # self._read_img_into_memory()
        # Display stats
        print('Number of images in {}: {:d}'.format(split, len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def apply_center_mask(self, img, mask_size=64):
        """Mask center part of image"""
        # Get upper-left pixel coordinate
        img_size = img.shape[-1]
        i = (img_size - mask_size) // 2
        masked_img = img.clone()
        masked_img[:, i : i + mask_size, i : i + mask_size] = 1

        return masked_img
    
    def apply_random_mask(self, img, mask_size=64):
        """Randomly masks image"""
        img_size=img.shape[-1]
        y1, x1 = np.random.randint(0, img_size - mask_size, 2)
        y2, x2 = y1 + mask_size, x1 + mask_size
        masked_part = img[:, y1:y2, x1:x2]
        masked_img = img.clone()
        masked_img[:, y1:y2, x1:x2] = 1

        return masked_img

    def __getitem__(self, index):

        _img = Image.open(self.image_list[index]['image']).convert('RGB')

        _target = Image.open(self.image_list[index]['label'])
        # print('_target',_target.size())
        if _target.mode is 'RGB':
            _target = _target.convert('L')
        _img_name = self.image_list[index]['image'].split('/')[-1]

        # _img = self.image_pool[index]
        # _target = self.label_pool[index]
        # _img_name = self.img_name_pool[index]
        
        anco_sample = {'image': _img, 'label': _target, 'img_name': _img_name}

        if self.transform is not None:
            anco_sample = self.transform(anco_sample)
        anco_sample['img1']=transforms.functional.rotate(anco_sample['image'],45)
        anco_sample['img2']=transforms.functional.rotate(anco_sample['image'],60)
        anco_sample['img3']=self.apply_center_mask(anco_sample['image'],mask_size=64)
        anco_sample['img4']=self.apply_random_mask(anco_sample['image'],mask_size=64)
        anco_sample['img5']=self.apply_random_mask(anco_sample['image'],mask_size=64)

        return anco_sample

    def _read_img_into_memory(self):

        img_num = len(self.image_list)
        for index in range(img_num):
            self.image_pool.append(Image.open(self.image_list[index]['image']).convert('RGB'))
            _target = Image.open(self.image_list[index]['label'])
            if _target.mode is 'RGB':
                _target = _target.convert('L')
            self.label_pool.append(_target)
            _img_name = self.image_list[index]['image'].split('/')[-1]
            self.img_name_pool.append(_img_name)


    def __str__(self):
        return 'Fundus(split=' + str(self.split) + ')'