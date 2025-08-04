import argparse
import cv2
import glob
import os
os.environ['CUDA_VISIBLE_DEVICES']="2"
os.environ['CUDA_LAUNCH_BLOCKING']="1"
warnings.filterwarnings('ignore')
from tqdm import tqdm
import torch
import pyiqa
import numpy as np
import warnings

from utils import img2tensor, tensor2img, imwrite
from archs.dgn_arch import DGN

val={'metrics':{'psnr':{'type':'psnr','crop_border':0,'test_y_channel':True, 'color_space':'ycbcr'},
                'ssim':{'type':'ssim','crop_border':0,'test_y_channel':True, 'color_space':'ycbcr'},
                'lpips':{'type':'lpips','better':'lower'},

}}


def main():
    """Inference demo for FeMaSR 
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input', type=str, default='inputs', help='Input image or folder')
    parser.add_argument('-igt', '--gt', type=str, default=None, help='gt image or folder')
    parser.add_argument('-id', type=str, default='inputs', help='Input depth image or folder')
    parser.add_argument('-idgt', type=str, default=None, help='depth gt image or folder')
    parser.add_argument('-w', '--weight', type=str, default='', help='path for model weights')
    parser.add_argument('-o', '--output', type=str, default='results', help='Output folder')
    parser.add_argument('-s', '--out_scale', type=int, default=4, help='The final upsampling scale of the image')
    parser.add_argument('--save_imgs',action='store_true',help="save results or not")
    parser.add_argument('-params',nargs='+',help="model parameters,[lq_stage,n_hg,input,middle,center,codebook_n,codebook_dim]") 
    args = parser.parse_args()
    #print(args.params)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    depthmap_plus = True if args.params[1]=='True'else False
    print("depthmap_plus=",depthmap_plus)

    weight_path = args.weight

    title='img_name,'
    metric_funcs = {}
    for _, opt in val['metrics'].items():
        mopt = opt.copy()
        name = mopt.pop('type', None)
        title+=name+','
        mopt.pop('better', None)
        metric_funcs[name] = pyiqa.create_metric(name, device='cuda', **mopt)
    # set up the model
    if args.params[0] == 'light':
        sr_model = DGN(embed_dim=96, depths=[6, 6, 6, 6], num_heads=[6, 6, 6, 6],upsampler='nearest+conv',depthmap_plus = depthmap_plus).to(device)
    elif args.params[0] == 'base':
        sr_model = DGN(embed_dim=96, depths=[6, 6, 6, 6,6,6], num_heads=[6, 6, 6, 6,6,6], upsampler='nearest+conv', depthmap_plus = depthmap_plus).to(device)
    elif args.params[0] == 'denoise':
        sr_model = DGN(upscale=1, embed_dim=96, depths=[6, 6, 6, 6, 6, 6], num_heads=[6, 6, 6, 6, 6, 6],upsampler='denoise', depthmap_plus=depthmap_plus).to(device)

    sr_model.load_state_dict(torch.load(weight_path)['params'], strict=True)
    sr_model.eval()
    
    print(args.output)
    os.makedirs(args.output, exist_ok=True)

    if os.path.isfile(args.input):
        paths = [args.input]
    else:
        paths = sorted(glob.glob(os.path.join(args.input, '*.png')))

    pbar = tqdm(total=len(paths), unit='image')
    metric_results = {
        metric: 0
        for metric in val['metrics'].keys()
    }
    for idx, path in enumerate(paths):

        img_name = os.path.basename(path)
        line = img_name+','

        if args.gt:
            gt_path = os.path.join(args.gt,img_name[:-7]+'.png') # xxxx_x4.png

        if depthmap_plus:
            depth_gt_path = os.path.join(args.idgt,img_name[:-7]+'.png') # xxxx_x4.png
            depth_path = os.path.join(args.id,img_name) # xxxx_x4.png

            depth = cv2.imread(depth_path,cv2.IMREAD_UNCHANGED)
            depth_tensor = img2tensor(depth).to(device)/255.
            depth_tensor = depth_tensor.unsqueeze(0)

            depth_gt = cv2.imread(depth_gt_path,cv2.IMREAD_UNCHANGED)
            depth_gt_tensor = img2tensor(depth_gt).to(device)/255.
            depth_gt_tensor = depth_gt_tensor.unsqueeze(0)

        pbar.set_description(f'Test {img_name}')

        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        img_tensor = img2tensor(img).to(device) / 255.
        img_tensor = img_tensor.unsqueeze(0)

        if args.gt:
            gt=cv2.imread(gt_path,cv2.IMREAD_UNCHANGED)
            gt_tensor = img2tensor(gt).to(device) / 255.
            gt_tensor = gt_tensor.unsqueeze(0)

        h, w = img_tensor.shape[2:]
        max_size=8000**2
        if depthmap_plus:
            if h * w < max_size:
                output,depth_output = sr_model.test(img_tensor,depth_tensor)
            else:
                output, depth_output = sr_model.test_tile(img_tensor,depth_tensor,tile_size=400)
            depth = torch.clamp(depth_output,0.0,1.0)
            depth = depth_output[0,:,:,:].cpu().numpy()
            depth = depth *255.0
            depth = depth.astype(np.uint8)
            depth = np.transpose(depth, (1, 2, 0)) 
            depth = cv2.cvtColor(depth, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(args.output,img_name[:-7]+'_depth.png'), depth)

        else:
            if h * w < max_size:
                output = sr_model.test(img_tensor)
            else:
                output= sr_model.test_tile(img_tensor,tile_size=400)

        if args.gt:
            H,W=gt_tensor.shape[2:]
            new_h=min(h*args.out_scale,H)
            new_w=min(w*args.out_scale,W)
            metric_data = [output[:,:,:new_h,:new_w].cpu(), gt_tensor[:,:,:new_h,:new_w].cpu()]
        for name, opt_ in val['metrics'].items():
            if args.gt ==None and not any(item in name for item in ['niqe','maniqa','topiq_nf','clipiqa','musiq','qalign']):
                continue
            if any(item in name for item in ['niqe','maniqa','topiq_nf','clipiqa','musiq','qalign']):
                tmp_result=metric_funcs[name](output)
            else:
                tmp_result = metric_funcs[name](*metric_data)
            metric_results[name] += tmp_result.item()
            if args.save_metrics:
                line+=str(tmp_result.item())+','
        output_img = tensor2img(output)
        if args.save_imgs:
            save_path = os.path.join(args.output, f'{img_name}')
            imwrite(output_img, save_path)
        pbar.update(1)
    pbar.close()
    for metric in metric_results.keys():
        metric_results[metric] /= (idx + 1)


if __name__ == '__main__':
    main()
