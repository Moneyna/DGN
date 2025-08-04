This is the official PyTorch codes for the paper  
Similarity Matters: A Novel Depth-guided Network for Image Restoration and A New Dataset


### PlantDR Dataset

We introduce PlantDR, a new dataset for training and evaluation, featuring **9,205** high-resolution images from 403 plant species. Collected in diverse outdoor settings with diverse depth and texture variations. It spans a comprehensive set of plant parts, including whole plants, flowers, leaves, stems, fruits, seeds and roots.

### Train DGN

```
# for SR
python basicsr/train.py -opt options/train_rdn_depthmap_bicubic_DF2K.yml
# for image Denoise
python basicsr/train.py -opt options/train_rdn_depthmap_bicubic_DF2K_Denoise.yml

```

### Test DGN

```
# for SR
python basicsr/inference_version4.py -params base True  -i {LQ_path} -igt {HQ_path} -id {depth_LQ_path} -idgt {depth_LQ_path} -w {model_ckpt_path}  -o {save_img_path} --save_imgs

# for image Denoise
python basicsr/inference_denoise.py -params base True  -i {LQ_path} -igt {HQ_path} -id {depth_LQ_path} -idgt {depth_LQ_path} -w {model_ckpt_path}  -o {save_img_path} --save_imgs
```

## License

<a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-sa/4.0/">Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License</a>.

## Acknowledgement

This project is based on [BasicSR](https://github.com/xinntao/BasicSR), [FeMaSR](https://github.com/chaofengc/FeMaSR), [HiTSR]()
