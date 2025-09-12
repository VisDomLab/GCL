import argparse
import os
import os.path as osp
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import tqdm
import random

from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms
from dataloaders import fundus_dataloader as DL
from dataloaders import custom_transforms as tr
from networks.deeplabv3 import DeepLab
from matplotlib import pyplot as plt
import torch.backends.cudnn as cudnn

# Set seed for reproducibility
seed = 3377
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
bceloss = torch.nn.BCELoss()
savefig = False
get_hd = False
if True:
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)




class GradCamModel(nn.Module):
    def __init__(self, model_file, args):
        super().__init__()
        self.gradients = None
        self.tensorhook = []
        self.layerhook = []
        self.selected_out = None
        
        self.pretrained = DeepLab(num_classes=2, backbone='mobilenet', output_stride=args.out_stride, sync_bn=args.sync_bn, freeze_bn=args.freeze_bn)
        if torch.cuda.is_available():
            self.pretrained = self.pretrained.cuda()
        print('==> Loading %s model file: %s' % (self.pretrained.__class__.__name__, model_file))
        checkpoint = torch.load(model_file)
        self.pretrained.load_state_dict(checkpoint['model_state_dict'])
        
        # self.layerhook.append(self.pretrained.decoder.last_conv_boundary.register_forward_hook(self.forward_hook()))
        # for p in self.pretrained.parameters():
        #     p.requires_grad = True

    def activations_hook(self, grad):
        self.gradients = grad

    def get_act_grads(self):
        return self.gradients


    # def forward_hook(self):
    #     def hook(module, inp, out):
    #         if out.requires_grad is False:  # Ensure the tensor requires gradient
    #             out.requires_grad_()
    #         self.selected_out = out
    #         self.tensorhook.append(out.register_hook(self.activations_hook))
    #     return hook

    def forward(self, x):
        self.preds, _, self.features = self.pretrained(x)
        return self.preds, self.features#, self.selected_out
    
    def remove_hooks(self):
        for h in self.tensorhook:
            h.remove()
        self.tensorhook = []

    def grad_cam(self, input_image, target_class=None):
        torch.set_grad_enabled(True)
        preds, features = self(input_image)
        
        # If target class is not specified, take the class with highest score
        # if target_class is None:
        #     target_class = preds.argmax(dim=1)
        
        # print('target classs')
        # print(target_class)

        # Step 3: Compute the gradient of the target class score w.r.t. activations
        # print(preds[:, target_class,:,:])
       
        #grads = torch.autograd.grad(preds[:,1,:,:].sum(), features, create_graph=False)[0]
        grads = torch.autograd.grad(preds[:,0,:,:].sum(), features, create_graph=False)[0]
        print("features",grads.shape)
        torch.set_grad_enabled(False)
        # Step 4: Global Average Pooling (GAP) to get the weights
        weights = F.adaptive_avg_pool2d(grads, 1)
        print('weights', weights.shape)
    

        # Step 5: Weighted sum of activations
        weighted_sum = (features * weights).sum(dim=1, keepdim=True).squeeze()
        #weighted_sum = (features * weights).sum(dim=1, keepdim=True)
        #weighted_sum = features * weights
        print("ws", weighted_sum.shape)


        # Step 6: ReLU activation
        relu_mask = (weighted_sum > 0).float()
        cam = relu_mask * weighted_sum  #size is 128x128
        print('can',cam.size())
        # Step 7: Upsampling
        cam = F.interpolate(cam.unsqueeze(1), size=input_image.shape[2:], mode="bilinear", align_corners=True).squeeze()
        
        print('rt',cam.unsqueeze(1).size())
        print('is', input_image.shape[2:])

        # Normalize between 0 and 1
        cam -= cam.min()
        cam /= cam.max()

        return cam.detach().cpu()

def main():
    # Argument Parsing
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-file', type=str, default='/data2/rini/SFDA-DPL-main/logs/source/checkpoint_200.pth.tar')
    parser.add_argument('--dataset', type=str, default='RIM-ONE_r3')
    parser.add_argument('--batchsize', type=int, default=8)
    parser.add_argument('--source', type=str, default='refuge')
    parser.add_argument('-g', '--gpu', type=int, default=0)
    parser.add_argument('--data-dir', default='/data2/rini/Fundusroi')
    parser.add_argument('--out-stride',type=int,default=16)
    parser.add_argument('--save-root-ent',type=str,default='./results/ent/')
    parser.add_argument('--save-root-mask',type=str,default='./results/mask/')
    parser.add_argument('--sync-bn',type=bool,default=True)
    parser.add_argument('--freeze-bn',type=bool,default=False)
    parser.add_argument('--test-prediction-save-path', type=str,default='./results/baseline/')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    composed_transforms_test = transforms.Compose([
        tr.Resize(512),
        tr.Normalize_tf(),
        tr.ToTensor()
    ])

    db_train = DL.FundusSegmentation(base_dir=args.data_dir, dataset=args.dataset, split='train', transform=composed_transforms_test)
    train_loader = DataLoader(db_train, batch_size=args.batchsize, shuffle=False, num_workers=1)

    model = GradCamModel(args.model_file, args).to("cuda")
    #model.train()
    model.eval()
    #---------------------------------------#
    
    save_dir = './saved_images0'
    #save_dir = './saved_images1'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    #---------------------------------------#

    for batch_idx, sample in tqdm.tqdm(enumerate(train_loader), total=len(train_loader), ncols=80, leave=False):
        #data, target = sample['image'], sample['map']
        data, target = sample['image'], sample['map']
        if torch.cuda.is_available():
            data, target = data.cuda(), target.cuda()
        
        cam = model.grad_cam(data)
        
        
        print("cam size",cam.size())
        
        
        print("data", data.shape[0])
        # import sys
        # sys.exit(0)
        for i in range(min(100, data.shape[0])):  # Saving only the first 2 images of the batch
            plt.figure(figsize=(10, 10))
            plt.subplot(1, 2, 1)
            plt.imshow(data[i].cpu().numpy().transpose(1, 2, 0))
            plt.title('Input Image')
            plt.subplot(1, 2, 2)
            plt.imshow(cam[i], cmap='jet')
            plt.title('Grad-CAM')

            # Save the image
            
            img_name = f"batch_{batch_idx}_img_{i}.png"
            img_path = os.path.join(save_dir, img_name)
            plt.savefig(img_path)
            plt.close()

        # Clear GPU memory for data, target, and cam
        if torch.cuda.is_available():
            del data, target, cam
            torch.cuda.empty_cache()
        model.remove_hooks()



if __name__ == '__main__':
    main()