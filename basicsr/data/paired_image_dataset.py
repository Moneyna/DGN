import os
import cv2
import random
import numpy as np
from torch.utils import data as data

from data.transforms import augment, paired_random_crop
from utils import FileClient, img2tensor
from utils.registry import DATASET_REGISTRY

from .data_util import make_dataset,input_mask_with_noise


def random_resize(img, scale_factor_w=1.,scale_factor_h=1.):
    return cv2.resize(img, None, fx=scale_factor_w, fy=scale_factor_h, interpolation=cv2.INTER_CUBIC)

def paired_resize(images, img_size):
    """
    调整图像对的大小，确保它们的大小一致。

    Args:
        images (list): 包含两个图像的列表，第一个是 img_gt，第二个是 img_lq。
        img_size (int or tuple): 目标大小。如果是 int，则调整为正方形；如果是 tuple，则调整为指定的宽高。

    Returns:
        tuple: 调整大小后的图像对 (img_gt, img_lq)。
    """
    img_gt, img_lq = images

    # 检查 img_size 的类型
    if isinstance(img_size, int):
        # 如果 img_size 是整数，则调整为正方形
        new_size = (img_size, img_size)
    elif isinstance(img_size, tuple) and len(img_size) == 2:
        # 如果 img_size 是元组，则使用指定的宽高
        new_size = img_size
    else:
        raise ValueError("img_size 必须是整数或包含两个元素的元组")

    # 调整 img_gt 的大小
    img_gt_resized = cv2.resize(img_gt, new_size, interpolation=cv2.INTER_CUBIC)

    # 调整 img_lq 的大小
    img_lq_resized = cv2.resize(img_lq, new_size, interpolation=cv2.INTER_CUBIC)

    return img_gt_resized, img_lq_resized

@DATASET_REGISTRY.register()
class PairedImageDataset(data.Dataset):
    """Paired image dataset for image restoration.

    Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc) and
    GT image pairs.

    There are three modes:
    1. 'lmdb': Use lmdb files.
        If opt['io_backend'] == lmdb.
    2. 'meta_info_file': Use meta information file to generate paths.
        If opt['io_backend'] != lmdb and opt['meta_info_file'] is not None.
    3. 'folder': Scan folders to generate paths.
        The rest.

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
            dataroot_gt (str): Data root path for gt.
            dataroot_lq (str): Data root path for lq.
            meta_info_file (str): Path for meta information file.
            io_backend (dict): IO backend type and other kwarg.
            filename_tmpl (str): Template for each filename. Note that the
                template excludes the file extension. Default: '{}'.
            gt_size (int): Cropped patched size for gt patches.
            use_flip (bool): Use horizontal flips.
            use_rot (bool): Use rotation (use vertical flip and transposing h
                and w for implementation).

            scale (bool): Scale, which will be added automatically.
            phase (str): 'train' or 'val'.
    """

    def __init__(self, opt):
        super(PairedImageDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']

        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
                
        self.lq_paths = make_dataset(self.lq_folder)
        self.gt_paths = make_dataset(self.gt_folder)

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(
                self.io_backend_opt.pop('type'), **self.io_backend_opt)

        scale = self.opt['scale']

        # Load gt and lq images. Dimension order: HWC; channel order: BGR;
        # image range: [0, 1], float32.
        gt_path = self.gt_paths[index]
        img_gt = cv2.imread(gt_path).astype(np.float32) / 255.
        lq_path = self.lq_paths[index]
        if gt_path != lq_path:
            t1 = gt_path.split("/")
            t2 = lq_path.split("/")
            t2[-1] = t1[-1][:-4] + t2[-1][-7:]
            lq_path = '/'.join(t2)
            # lq_path=lq_path.replace(t2[-1][:-7],t1[-1][:-4])
        img_lq = cv2.imread(lq_path).astype(np.float32) / 255.

        # augmentation for training
        if self.opt['phase'] == 'train':
            #input_gt_size = img_gt.shape[0]
            #input_lq_size = img_lq.shape[0]
            input_gt_h,input_gt_w = img_gt.shape[0],img_gt.shape[1]
            input_lq_h,input_lq_w = img_lq.shape[0],img_lq.shape[1]
            gt_size = self.opt['gt_size']

            # if input_gt_h >= input_gt_w:
            #     img_gt = np.rot90(img_gt, k=1, axes=(0, 1))  # 逆时针 90°
            #     img_lq = np.rot90(img_lq, k=1, axes=(0, 1))
            #     input_gt_h, input_gt_w = img_gt.shape[0], img_gt.shape[1]
            #     input_lq_h, input_lq_w = img_lq.shape[0], img_lq.shape[1]

            if input_gt_h < gt_size or input_gt_w < gt_size:
                pad_h = max(0, gt_size - input_gt_h)
                pad_w = max(0, gt_size - input_gt_w)
                img_gt = cv2.copyMakeBorder(img_gt, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                img_lq = cv2.copyMakeBorder(img_lq, 0, pad_h//scale, 0, pad_w//scale, cv2.BORDER_REFLECT_101)
                input_gt_h, input_gt_w = img_gt.shape[0], img_gt.shape[1]
                input_lq_h, input_lq_w = img_lq.shape[0], img_lq.shape[1]

            if self.opt['use_resize_crop']:
                # random resize
                #input_gt_random_size = random.randint(gt_size, input_gt_size)
                #input_gt_random_size = input_gt_random_size - input_gt_random_size % scale # make sure divisible by scale 
                #resize_factor = input_gt_random_size / input_gt_size
                #img_gt = random_resize(img_gt, resize_factor)
                #img_lq = random_resize(img_lq, resize_factor)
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
                img_lq = random_resize(img_lq, scale_factor_w=resize_factor_w,scale_factor_h=resize_factor_h)

                # random crop
                img_gt, img_lq = paired_random_crop(img_gt, img_lq, gt_size, scale, gt_path)

                #TODO:Mask
                if self.opt.get('if_mask'):
                    img_lq = input_mask_with_noise(img_lq, mask1=self.opt['mask1'], mask2=self.opt['mask2'])
            # flip, rotation
            img_gt, img_lq = augment([img_gt, img_lq], self.opt['use_flip'],
                                     self.opt['use_rot'])

        if self.opt['phase'] != 'train':
            crop_eval_size = self.opt.get('crop_eval_size', None)
            if crop_eval_size:
                input_gt_size = img_gt.shape[0]
                input_lq_size = img_lq.shape[0]
                # img_gt, img_lq = paired_random_crop(img_gt, img_lq, crop_eval_size, scale, gt_path)
                img_gt,img_lq = paired_resize([img_gt,img_lq],crop_eval_size)
            if self.opt.get('if_mask'):
                img_lq = input_mask_with_noise(img_lq, mask1=self.opt['mask1'], mask2=self.opt['mask2'])

        # TODO: color space transform
        # BGR to RGB, HWC to CHW, numpy to tensor
        img_gt, img_lq = img2tensor([img_gt, img_lq], bgr2rgb=True, float32=True)

        temp={
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': lq_path,
            'gt_path': gt_path
        }
 
        #print("datas=",temp)
        return temp

    def __len__(self):
        return len(self.gt_paths)
