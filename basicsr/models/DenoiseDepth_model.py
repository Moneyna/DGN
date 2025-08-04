from collections import OrderedDict
from os import path as osp
from tqdm import tqdm

import torch
import torch.nn.functional as F
import torchvision.utils as tvu

from archs import build_network
from losses import build_loss
from utils import get_root_logger, imwrite, tensor2img, img2tensor
from utils.registry import MODEL_REGISTRY
from .base_model import BaseModel
from torch.nn.utils import clip_grad_norm_
import copy
from archs.depth_anything_v2.dpt import DepthAnythingV2

import pyiqa


@MODEL_REGISTRY.register()
class DenoiseDepthModel(BaseModel):
    def __init__(self, opt):
        super().__init__(opt)

        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        path = '/data/hejunyi/code/ex13/Depth-Anything-V2/model_zoo/depth_anything_v2_vitl.pth'
        depth_anything = DepthAnythingV2(**model_configs['vitl'])
        depth_anything.load_state_dict(torch.load(path, map_location='cpu'))
        self.depth_anything = depth_anything.eval()
        self.depth_anything = self.model_to_device(self.depth_anything)
        self.input_size = 518

        self.depthmap_plus = self.opt['network_g'].get('depthmap_plus', False)

         # define network
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)

        self.scale = self.opt['scale']

        # define metric functions 
        if self.opt['val'].get('metrics') is not None:
            self.metric_funcs = {}
            for _, opt in self.opt['val']['metrics'].items(): 
                mopt = opt.copy()
                name = mopt.pop('type', None)
                mopt.pop('better', None)
                self.metric_funcs[name] = pyiqa.create_metric(name, device=self.device, **mopt)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        logger = get_root_logger()
        if load_path is not None:
            logger.info(f'Loading net_g from {load_path}')
            self.load_network(self.net_g, load_path, self.opt['path']['strict_load'])
            frozen_module_keywords = self.opt['network_g'].get('frozen_module_keywords', None)
            if frozen_module_keywords is not None:
                for name, module in self.net_g.named_modules():
                    for fkw in frozen_module_keywords:
                        if fkw in name:
                            for p in module.parameters():
                                p.requires_grad = False
                            break
            
        if self.is_train:
            self.init_training_settings()
            self.use_dis = (self.opt['train'].get('gan_opt'))
            if self.opt['network_d'] is not None:
                self.net_d_best = copy.deepcopy(self.net_d)
        
        self.net_g_best = copy.deepcopy(self.net_g)
        #self.net_g_last = copy.deepcopy(self.net_g)

    def init_training_settings(self):
        logger = get_root_logger()
        train_opt = self.opt['train']
        self.net_g.train()

        # define network net_d
        if self.opt['network_d'] is not None:
            self.net_d = build_network(self.opt['network_d'])
            self.net_d = self.model_to_device(self.net_d)
            # load pretrained d models
            load_path = self.opt['path'].get('pretrain_network_d', None)
            # print(load_path)
            if load_path is not None:
                logger.info(f'Loading net_d from {load_path}')
                self.load_network(self.net_d, load_path, self.opt['path'].get('strict_load_d', True))

            self.net_d.train()
    
        # define losses
        if train_opt.get('depth_pixel_opt'):
            self.cri_depth_pix = build_loss(train_opt['depth_pixel_opt']).to(self.device)
        else:
            self.cri_depth_pix = None

        if train_opt.get('depth_affInv_opt'):
            self.cri_affinv = build_loss(train_opt['depth_affInv_opt']).to(self.device)
        else:
            self.cri_affinv = None

        if train_opt.get('depth_opt'):
            self.cri_depthAN = build_loss(train_opt['depth_opt']).to(self.device)
        else:
            self.cri_depthAN = None

        if train_opt.get('fre_opt'):
            self.cri_fre = build_loss(train_opt['fre_opt']).to(self.device)
        else:
            self.cri_fre = None

        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('perceptual_opt'):
            self.cri_perceptual = build_loss(train_opt['perceptual_opt']).to(self.device)
            self.model_to_device(self.cri_perceptual)
        else:
            self.cri_perceptual = None

        if train_opt.get('gan_opt'):
            self.cri_gan = build_loss(train_opt['gan_opt']).to(self.device)

        if self.opt['network_d'] is not None:
            self.net_d_iters = train_opt.get('net_d_iters', 1)
            self.net_d_init_iters = train_opt.get('net_d_init_iters', 0)

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()
    
    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            optim_params.append(v)
            if not v.requires_grad:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')

        # optimizer g
        optim_type = train_opt['optim_g'].pop('type')
        optim_class = getattr(torch.optim, optim_type)
        self.optimizer_g = optim_class(optim_params, **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)

        # optimizer d
        if self.opt['network_d'] is not None:
            optim_type = train_opt['optim_d'].pop('type')
            optim_class = getattr(torch.optim, optim_type)
            self.optimizer_d = optim_class(self.net_d.parameters(), **train_opt['optim_d'])
            self.optimizers.append(self.optimizer_d)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

        if 'depth_gt' in data:
            self.depth_gt = data['depth_gt'].to(self.device)
            if data['if_paired']:
                self.depth_lq = data['depth_lq'].to(self.device)
            else:
                self.depth_lq = self.depth_anything.infer_image(self.lq, self.input_size)
                self.depth_lq = (self.depth_lq - self.depth_lq.min()) / (self.depth_lq.max() - self.depth_lq.min())
        else:
            self.depth_gt = None
            self.depth_lq = None

    def optimize_parameters(self, current_iter):
        train_opt = self.opt['train']

        if self.opt['network_d'] is not None:
            for p in self.net_d.parameters():
                p.requires_grad = False
        self.optimizer_g.zero_grad()


        if self.depthmap_plus:
            self.output, self.depth_output = self.net_g(self.lq, self.depth_lq)
        else:
            self.output = self.net_g(self.lq)

        l_g_total = 0
        loss_dict = OrderedDict()

        # ===================================================
        # depth_loss
        if self.depthmap_plus:
            if self.cri_depth_pix:
                l_depth_pix = self.cri_depth_pix(self.depth_output, self.depth_gt)
                l_g_total += l_depth_pix
                loss_dict['l_depth_pix'] = l_depth_pix

            if self.cri_affinv:
                l_affinv = self.cri_affinv(self.depth_output, self.depth_gt)
                l_g_total += l_affinv
                loss_dict['l_affinv'] = l_affinv

        if self.cri_depthAN:
            l_depth = self.cri_depthAN(self.output, self.depth_gt)
            l_g_total += l_depth
            loss_dict['l_depth'] = l_depth

        # pixel loss
        if self.cri_fre:
            l_fre = self.cri_fre(self.output, self.gt)
            l_g_total += l_fre
            loss_dict['l_fre'] = l_fre

        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_g_total += l_pix
            loss_dict['l_pix'] = l_pix

        # perceptual loss
        if self.cri_perceptual:
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_g_total += l_percep.mean()
                loss_dict['l_percep'] = l_percep.mean()
            if l_style is not None:
                l_g_total += l_style
                loss_dict['l_style'] = l_style
        
        # gan loss
        if self.use_dis and current_iter > train_opt['net_d_init_iters']:
            fake_g_pred = self.net_d(self.output)
            l_g_gan = self.cri_gan(fake_g_pred, True, is_disc=False)
            l_g_total += l_g_gan
            loss_dict['l_g_gan'] = l_g_gan

        l_g_total.mean().backward()
        self.optimizer_g.step()

        # optimize net_d
        if self.opt['network_d'] is not None:
            self.fixed_disc = self.opt['train'].get('fixed_disc', False)
            if not self.fixed_disc and self.use_dis and current_iter > train_opt['net_d_init_iters']:
                for p in self.net_d.parameters():
                    p.requires_grad = True
                self.optimizer_d.zero_grad()
                # real
                real_d_pred = self.net_d(self.gt)
                l_d_real = self.cri_gan(real_d_pred, True, is_disc=True)
                loss_dict['l_d_real'] = l_d_real
                loss_dict['out_d_real'] = torch.mean(real_d_pred.detach())
                l_d_real.backward()
                # fake
                fake_d_pred = self.net_d(self.output.detach())
                l_d_fake = self.cri_gan(fake_d_pred, False, is_disc=True)
                loss_dict['l_d_fake'] = l_d_fake
                loss_dict['out_d_fake'] = torch.mean(fake_d_pred.detach())
                l_d_fake.backward()
                self.optimizer_d.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)
        
    def test(self):
        self.net_g.eval()
        net_g = self.get_bare_model(self.net_g)
        min_size = 8000 * 8000 # use smaller min_size with limited GPU memory
        lq_input = self.lq
        _, _, h, w = lq_input.shape
        if self.depthmap_plus:
            if h*w < min_size:
                self.output, self.depth_output = net_g.test(lq_input, self.depth_lq)
            else:
                self.output, self.depth_output = net_g.test_tile(lq_input, self.depth_lq)
        else:
            if h*w < min_size:
                self.output = net_g.test(lq_input)
            else:
                self.output = net_g.test_tile(lq_input)
        self.net_g.train()
        
    def dist_validation(self, dataloader, current_iter, tb_logger, save_img, save_as_dir=None):
        logger = get_root_logger()
        logger.info('Only support single GPU validation.')
        self.nondist_validation(dataloader, current_iter, tb_logger, save_img, save_as_dir)

    def nondist_validation(self, dataloader, current_iter, tb_logger,
                           save_img, save_as_dir):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {
                metric: 0
                for metric in self.opt['val']['metrics'].keys()
            }
            
        pbar = tqdm(total=len(dataloader), unit='image')

        if with_metrics:
            if not hasattr(self, 'metric_results'):  # only execute in the first run
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            # initialize the best metric results for each dataset_name (supporting multiple validation datasets)
            self._initialize_best_metric_results(dataset_name)

            # zero self.metric_results
            self.metric_results = {metric: 0 for metric in self.metric_results}
            self.key_metric = self.opt['val'].get('key_metric') 

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)
            self.test()
            
            sr_img = tensor2img(self.output)
            metric_data = [img2tensor(sr_img).unsqueeze(0) / 255, self.gt]

            # tentative for out of GPU memory
            del self.lq
            del self.output
            torch.cuda.empty_cache()

            if save_img:
                if self.opt['is_train']:
                    save_img_path = osp.join(self.opt['path']['visualization'], 'image_results',
                                             f'{current_iter}', 
                                             f'{img_name}.png')
                else:
                    if self.opt['val']['suffix']:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_{self.opt["val"]["suffix"]}.png')
                    else:
                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_{self.opt["name"]}.png')
                if save_as_dir:
                    save_as_img_path = osp.join(save_as_dir, f'{img_name}.png')
                    imwrite(sr_img, save_as_img_path)
                imwrite(sr_img, save_img_path)

            if with_metrics:
                # calculate metrics
                for name, opt_ in self.opt['val']['metrics'].items():
                    tmp_result = self.metric_funcs[name](*metric_data)
                    self.metric_results[name] += tmp_result.item() 

            pbar.update(1)
            pbar.set_description(f'Test {img_name}')

        pbar.close()
            
        if with_metrics:
            # calculate average metric
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)
            
            if self.key_metric is not None:
                # If the best metric is updated, update and save best model
                to_update = self._update_best_metric_result(dataset_name, self.key_metric, self.metric_results[self.key_metric], current_iter)
            
                if to_update:
                    for name, opt_ in self.opt['val']['metrics'].items():
                        self._update_metric_result(dataset_name, name, self.metric_results[name], current_iter)
                    self.copy_model(self.net_g, self.net_g_best)
                    self.save_network(self.net_g, 'net_g_best', '')
                    if self.opt['network_d'] is not None:
                        self.copy_model(self.net_d, self.net_d_best)
                        self.save_network(self.net_d, 'net_d_best', '')
            else:
                # update each metric separately 
                updated = []
                for name, opt_ in self.opt['val']['metrics'].items():
                    tmp_updated = self._update_best_metric_result(dataset_name, name, self.metric_results[name], current_iter)
                    updated.append(tmp_updated)
                # save best model if any metric is updated 
                if sum(updated): 
                    self.copy_model(self.net_g, self.net_g_best)
                    self.save_network(self.net_g, 'net_g_best', '')
                    if self.opt['network_d'] is not None:
                        self.copy_model(self.net_d, self.net_d_best)
                        self.save_network(self.net_d, 'net_d_best', '')

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)
            
    def _log_validation_metric_values(self, current_iter, dataset_name, tb_logger):
        log_str = f'Validation {dataset_name}\n'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
            if hasattr(self, 'best_metric_results'):
                log_str += (f'\tBest: {self.best_metric_results[dataset_name][metric]["val"]:.4f} @ '
                            f'{self.best_metric_results[dataset_name][metric]["iter"]} iter')
            log_str += '\n'

        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{dataset_name}/{metric}', value, current_iter)

    def get_current_visuals(self):
        vis_samples = 16
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()[:vis_samples]
        out_dict['result'] = self.output.detach().cpu()[:vis_samples]
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()[:vis_samples]
        return out_dict

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        if self.opt['network_d'] is not None:
            self.save_network(self.net_d, 'net_d', current_iter)
        self.save_training_state(epoch, current_iter)
