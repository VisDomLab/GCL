import numpy as np
import matplotlib.pyplot as plt
# data=np.load('/data3/sfd/SFDA-DPL-main/generate_pseudo/pseudolabel_D2.npz', allow_pickle=True)
# print(type(data))

# my_array=data[data.files[0]]
# print(my_array)
# plt.imshow(my_array)
# plt.show()
# import numpy as np
# infile = "/data3/sfd/SFDA-DPL-main/generate_pseudo/pseudolabel_D2.npz"
# inData = np.load( infile, allow_pickle=True)
# for varName in inData.files:
#     exec(varName + " = inData['" + varName + "']")
# def importEverything(infile):
#     for varName in inData.files:
#         exec(varName + " = inData['" + varName + "']")

# importEverything(infile)
# print()


#with np.load('/data3/sfd/SFDA-DPL-main/generate_pseudo/pseudolabel_D2.npz', allow_pickle=True) as data:
    #a = data['arr_0']

#print(a[1...])


from numpy import load

data = load('/data3/sfd/SFDA-DPL-main/generate_pseudo/pseudolabel_D2.npz', allow_pickle=True)
lst = data.files
for item in lst:
    print(item)
    print(data[item])
my_array=data[data.files[0]]

import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from PIL import Image 
import PIL 

dfile = "/data3/sfd/SFDA-DPL-main/generate_pseudo/pseudolabel_D2.npz"
images = np.load(dfile,allow_pickle=True)["arr_0"]
#images["arr_0"].shape()
#plt.imshow(images)
#tensor=images
#tran = transforms.ToPILImage()
#img = tran(tensor)
plt.imshow(images)

