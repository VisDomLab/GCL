# Grad-CL: Source Free Domain Adaptation with Gradient Guided Feature Disalignment

Pytorch implementation of our Grad-CL: Source Free Domain Adaptation with Gradient Guided Feature Disalignment. <br/>

## Paper
[Grad-CL: Source Free Domain Adaptation
with Gradient Guided Feature Disalignment] BMVC2025
<p align="center">
  <img src="figure/framework.png">
</p>

## Installation
* Install Pytorch 0.4.1 and CUDA 9.0 (Note that the results reported in the paper are obtained by running the code on this Pytorch version. As raised by the issue, using higher version of Pytorch may seem to have a performance decrease on optic cup segmentation.)
* Clone this repo



## Train
* Download datasets from [here](https://drive.google.com/file/d/1B7ArHRBjt2Dx29a3A6X_lGhD0vDVr3sy/view).
* Download source domain model from [here](https://www.dropbox.com/s/qygkmpm6ez6bojd/source_model.pth.tar?dl=0) or specify the data path in `./train_source.py` and then train `./train_source.py`.
* Save source domain model into folder `./logs/source`.
* Generate pseudolabels
* Save generated pseudo labels into folder `./generate_pseudo`.
* Run `./train_targetexp.py` to start the target domain training process.

## Acknowledgement
The code for source domain training is modified from [BEAL](https://github.com/emma-sjwang/BEAL). 


## Note
* Contact: Cheng Chen (chencheng236@gmail.com)
