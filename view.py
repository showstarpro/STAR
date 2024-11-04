import sys
import os
import requests

import torch
import numpy as np

import matplotlib.pyplot as plt
from PIL import Image


import models_pretrain
from einops import rearrange

# define the utils

imagenet_mean = np.array([0.485, 0.456, 0.406])
imagenet_std = np.array([0.229, 0.224, 0.225])

def show_image(image, title=''):
    # image is [H, W, 3]
    assert image.shape[2] == 3
    plt.imshow(torch.clip((image * imagenet_std + imagenet_mean) * 255, 0, 255).int())
    plt.title(title, fontsize=16)
    plt.axis('off')
    return

def prepare_model(chkpt_dir, arch='arm_base_pz16'):
    # build model
    model = getattr(models_pretrain, arch)()
    # load model
    checkpoint = torch.load(chkpt_dir, map_location='cpu')
    msg = model.load_state_dict(checkpoint['model'], strict=False)
    print(msg)
    return model

def run_one_image(img, model):
    x = torch.tensor(img)

    # make it a batch-like
    x = x.unsqueeze(dim=0)
    x = torch.einsum('nhwc->nchw', x)

    x = x.cuda()
    # run MAE
    loss, y = model(x.float())

    x_path = model.patchify(x.float())
    B, N, C = x_path.shape
    H, W = int(np.sqrt(N)), int(np.sqrt(N))
    x_path = x_path.reshape(B, H, W, C)
    x_path = rearrange(x_path, "b (h p1) (w p2) c -> b (h w) (p1 p2) c", p1=4, p2=4)
    b, hw, pp, c = x_path.shape
    x_path = x_path[:,:1,:].reshape(B, -1, C)
    x_y = torch.cat([x_path, y], dim=1)
    
    x_y = x_y.reshape(B, hw, pp, c)
    x_y = rearrange(x_y, "b (h w) (p1 p2) c -> b (h p1) (w p2) c", h=3, p1=4)
    
    x_y = x_y.reshape(B, -1, C)
    x_y = model.unpatchify(x_y)
    x_y = torch.einsum('nchw->nhwc', x_y).detach().cpu()


    x = torch.einsum('nchw->nhwc', x)


    # make the plt figure larger
    plt.rcParams['figure.figsize'] = [24, 24]

    plt.subplot(1, 4, 1)
    show_image(x[0].cpu(), "original")


    plt.subplot(1, 4, 3)
    show_image(x_y[0].cpu(), "reconstruction")


    plt.show()
    plt.savefig('./arm_base.jpg') 

# load an image
img_url = 'https://user-images.githubusercontent.com/11435359/147738734-196fd92f-9260-48d5-ba7e-bf103d29364d.jpg' # fox, from ILSVRC2012_val_00046145
# img_url = 'https://user-images.githubusercontent.com/11435359/147743081-0428eecf-89e5-4e07-8da5-a30fd73cc0ba.jpg' # cucumber, from ILSVRC2012_val_00047851
img = Image.open(requests.get(img_url, stream=True).raw)
img = img.resize((192, 192))
img = np.array(img) / 255.

assert img.shape == (192, 192, 3)

# normalize by ImageNet mean and std
img = img - imagenet_mean
img = img / imagenet_std

# plt.rcParams['figure.figsize'] = [5, 5]
# show_image(torch.tensor(img))


# This is an MAE model trained with pixels as targets for visualization (ViT-Large, training mask ratio=0.75)

# download checkpoint if not exist
# !wget -nc https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_large.pth

chkpt_dir = '/lpai/volumes/so-volume-ga/lhp/mam/arm_base_l40s/checkpoint-199.pth'
model_arm = prepare_model(chkpt_dir, 'arm_base_pz16')
print('Model loaded.')


# make random mask reproducible (comment out to make it change)
torch.manual_seed(2)
print('MAE with pixel reconstruction:')
model_arm = model_arm.cuda()
run_one_image(img, model_arm)