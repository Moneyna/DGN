import os
import cv2
import random
import numpy as np
import torch
from torch.utils import data as data

from data.transforms import augment, paired_random_crop
from utils import FileClient, img2tensor
from utils.registry import DATASET_REGISTRY

from .data_util import make_dataset,input_mask_with_noise


def random_resize(img, scale_factor_w=1.,scale_factor_h=1.):
    return cv2.resize(img, None, fx=scale_factor_w, fy=scale_factor_h, interpolation=cv2.INTER_CUBIC)

@DATASET_REGISTRY.register()
class DenoiseDepthImageDataset(data.Dataset):

    def __init__(self, opt):
        super(DenoiseDepthImageDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']

        self.gt_folder = opt['dataroot_gt']
        if 'dataroot_lq' in opt:
            self.lq_folder = opt['dataroot_lq']
            self.if_paired = True
        else:
            self.lq_folder = self.gt_folder
            self.if_paired = False
        self.depth_gt_folder, self.depth_lq_folder = opt['depth_dataroot_gt'], opt['depth_dataroot_lq']

        self.lq_paths = make_dataset(self.lq_folder)
        self.gt_paths = make_dataset(self.gt_folder)

        self.depth_lq_paths = make_dataset(self.depth_lq_folder)
        self.depth_gt_paths = make_dataset(self.depth_gt_folder)

        self.sigma = opt['sigma'] if opt['sigma'] else [0, 75]
        self.sigma_min, self.sigma_max = self.sigma[0], self.sigma[1]


    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale'] if 'scale' in self.opt else 1

        # Load gt and lq images. Dimension order: HWC; channel order: BGR;
        # image range: [0, 1], float32.
        gt_path = self.gt_paths[index]
        img_gt = cv2.imread(gt_path).astype(np.float32) / 255.
        lq_path = self.lq_paths[index]

        t1 = gt_path.split("/")
        t2 = lq_path.split("/")
        img_name = t1[-1]

        if gt_path != lq_path:
            t2[-1] = t1[-1][:-4] + t2[-1][-7:]
            lq_path = '/'.join(t2)
        depth_gt_path = os.path.join(os.path.dirname(self.depth_gt_paths[index]), img_name[:-4] + '.png')
        if self.if_paired:
            depth_lq_path = os.path.join(os.path.dirname(self.depth_lq_paths[index]),img_name[:-4] + t2[-1][-7:-4] + '.png')
        else:
            depth_lq_path = depth_gt_path
        img_lq = cv2.imread(lq_path).astype(np.float32) / 255.
        depth_lq = cv2.imread(depth_lq_path,cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.
        depth_gt = cv2.imread(depth_gt_path,cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.

        # augmentation for training
        if self.opt['phase'] == 'train':
            input_gt_h,input_gt_w = img_gt.shape[0],img_gt.shape[1]
            input_lq_h,input_lq_w = img_lq.shape[0],img_lq.shape[1]
            gt_size = self.opt['gt_size']

            if input_gt_h < gt_size or input_gt_w < gt_size:
                pad_h = max(0, gt_size - input_gt_h)
                pad_w = max(0, gt_size - input_gt_w)
                img_gt = cv2.copyMakeBorder(img_gt, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                depth_gt = cv2.copyMakeBorder(depth_gt, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                img_lq = cv2.copyMakeBorder(img_lq, 0, pad_h//scale, 0, pad_w//scale, cv2.BORDER_REFLECT_101)
                depth_lq = cv2.copyMakeBorder(depth_lq, 0, pad_h//scale, 0, pad_w//scale, cv2.BORDER_REFLECT_101)
                input_gt_h, input_gt_w = img_gt.shape[0], img_gt.shape[1]
                input_lq_h, input_lq_w = img_lq.shape[0], img_lq.shape[1]

            if self.opt['use_resize_crop']:
                # random resize
                # h
                input_gt_random_h = random.randint(gt_size, input_gt_h)
                input_gt_random_h = input_gt_random_h - input_gt_random_h % scale # make sure divisible by scale
                resize_factor_h = input_gt_random_h / input_gt_h
                # w
                input_gt_random_w = random.randint(gt_size, input_gt_w)
                input_gt_random_w = input_gt_random_w - input_gt_random_w % scale  # make sure divisible by scale
                resize_factor_w = input_gt_random_w / input_gt_w
                # random_resize
                img_gt = random_resize(img_gt, scale_factor_w=resize_factor_w,scale_factor_h=resize_factor_h)
                depth_gt = random_resize(depth_gt, scale_factor_w=resize_factor_w,scale_factor_h=resize_factor_h)
                img_lq = random_resize(img_lq, scale_factor_w=resize_factor_w,scale_factor_h=resize_factor_h)
                depth_lq = random_resize(depth_lq, scale_factor_w=resize_factor_w,scale_factor_h=resize_factor_h)

                # random crop
                [img_gt,depth_gt], [img_lq,depth_lq] = paired_random_crop([img_gt,depth_gt], [img_lq,depth_lq], gt_size, scale, gt_path)

            # flip, rotation
            img_gt,depth_gt, img_lq,depth_lq = augment([img_gt,depth_gt, img_lq,depth_lq], self.opt['use_flip'],self.opt['use_rot'])

        if self.opt['phase'] != 'train':
            crop_eval_size = self.opt.get('crop_eval_size', None)
            if crop_eval_size:
                input_gt_size = img_gt.shape[0]
                input_lq_size = img_lq.shape[0]
                [img_gt,depth_gt], [img_lq,depth_lq]  = paired_random_crop([img_gt,depth_gt], [img_lq,depth_lq], crop_eval_size, scale, gt_path)

        # TODO: color space transform
        # BGR to RGB, HWC to CHW, numpy to tensor
        img_gt,depth_gt, img_lq,depth_lq = img2tensor([img_gt,depth_gt, img_lq,depth_lq], bgr2rgb=True, float32=True)
        noise_level = torch.FloatTensor([np.random.uniform(self.sigma_min, self.sigma_max)]) / 255.0
        noise_level_map = torch.ones((1, img_lq.size(1), img_lq.size(2))).mul_(noise_level).float()
        if not self.if_paired:
            noise_level = torch.FloatTensor([np.random.uniform(self.sigma_min, self.sigma_max)]) / 255.0

            noise = torch.randn(img_lq.size()).mul_(noise_level).float()
            img_lq.add_(noise)

        temp={
            'if_paired': self.if_paired,
            'lq': img_lq,
            'gt': img_gt,
            'depth_lq': depth_lq,
            'depth_gt': depth_gt,
            'lq_path': lq_path,
            'gt_path': gt_path,
            'noise_level_map': noise_level_map,
        }
 
        return temp

    def __len__(self):
        return len(self.gt_paths)
