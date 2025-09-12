import torch
import torch.nn as nn
import torch.nn.functional as F
from networks.sync_batchnorm.batchnorm import SynchronizedBatchNorm2d
from networks.aspp import build_aspp
from networks.decoder import build_decoder
from networks.backbone import build_backbone


class bayesian_categorical_crossentropy(nn.Module):
    def __init__(self, T, num_classes):
        super(bayesian_categorical_crossentropy, self).__init__()
        self.T = T
        self.ELU = nn.ELU()
        self.num_classes = num_classes
        self.categorical_crossentropy = nn.CrossEntropyLoss()

    def bayesian_categorical_crossentropy_internal(self, logit, var, true):

        std = torch.sqrt(var) + 1e-15
        variance_depressor = torch.exp(var) - torch.ones_like(var)
        undistorted_loss = self.categorical_crossentropy(logit+1e-15,true) #In pytorch loss (output,target)
        
        #iterable = torch.autograd.Variable(np.ones(self.T))
        dist = torch.distributions.normal.Normal(torch.zeros_like(std), std)
        
        monte_carlo = [self.gaussian_categorical_crossentropy(logit, true, dist, undistorted_loss, self.num_classes) for _ in range(self.T)]
        monte_carlo = torch.stack(monte_carlo)
        variance_loss = torch.mean(monte_carlo,axis = 0) * undistorted_loss
        
        loss_final = variance_loss + undistorted_loss + variance_depressor
        # reduction of loss required. Taking mean() as that is what happens in batched crossentropy
        return loss_final.mean()
    
    def gaussian_categorical_crossentropy(self, logit, true, dist, undistorted_loss, num_classes):
        std_samples = torch.squeeze(torch.transpose(dist.sample((num_classes,)), 0,1))
        #print("########### pred",pred.shape," std samples ",std_samples.shape)
        distorted_loss = self.categorical_crossentropy(logit + 1e-15 + std_samples, true)
        diff = undistorted_loss - distorted_loss
        return -1*self.ELU(diff)
    
    def forward(self, logit, var, true):
        return self.bayesian_categorical_crossentropy_internal(logit, var, true)


class DeepLab_AL(nn.Module):
    def __init__(self, backbone='resnet', output_stride=16, num_classes=21,
                 sync_bn=True, freeze_bn=False):
        super(DeepLab_AL, self).__init__()
        if backbone == 'drn':
            output_stride = 8

        if sync_bn == True:
            BatchNorm = SynchronizedBatchNorm2d
        else:
            BatchNorm = nn.BatchNorm2d

        self.backbone = build_backbone(backbone, output_stride, BatchNorm)
        self.aspp = build_aspp(backbone, output_stride, BatchNorm)
        self.decoder = build_decoder(num_classes, backbone, BatchNorm)
        self.decoder.last_conv[3] = torch.nn.Identity()
        self.logit_layer = nn.Conv2d(305, num_classes, kernel_size=(1, 1), stride=(1, 1))
        self.varince_layer = nn.Conv2d(305,1,kernel_size=(1, 1), stride=(1, 1)) 
        self.softplus = nn.Softplus()

        if freeze_bn:
            self.freeze_bn()

    def forward(self, input):
        x, low_level_feat = self.backbone(input)
        x = self.aspp(x)
        feature = x
        x1, x2, feature_last = self.decoder(x, low_level_feat)

        x2 = F.interpolate(x2, size=input.size()[2:], mode='bilinear', align_corners=True)
        x1 = F.interpolate(x1, size=input.size()[2:], mode='bilinear', align_corners=True)
        varience_pre = self.varince_layer(x1)
        variance = self.softplus(varience_pre)
        logit = self.logit_layer(x1)
        return logit, variance, feature_last


    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, SynchronizedBatchNorm2d):
                m.eval()
            elif isinstance(m, nn.BatchNorm2d):
                m.eval()

    def get_1x_lr_params(self):
        modules = [self.backbone]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if isinstance(m[1], nn.Conv2d) or isinstance(m[1], SynchronizedBatchNorm2d) \
                        or isinstance(m[1], nn.BatchNorm2d):
                    for p in m[1].parameters():
                        if p.requires_grad:
                            yield p

    def get_10x_lr_params(self):
        modules = [self.aspp, self.decoder]
        for i in range(len(modules)):
            for m in modules[i].named_modules():
                if isinstance(m[1], nn.Conv2d) or isinstance(m[1], SynchronizedBatchNorm2d) \
                        or isinstance(m[1], nn.BatchNorm2d):
                    for p in m[1].parameters():
                        if p.requires_grad:
                            yield p


if __name__ == "__main__":
    model = DeepLab(backbone='mobilenet', output_stride=16)
    model.eval()
    input = torch.rand(1, 3, 513, 513)
    output = model(input)
    print(output.size())


