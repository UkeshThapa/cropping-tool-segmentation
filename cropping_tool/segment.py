'''
Image segmentation is done using the Deeplabv3 plus model
Model trained on dataset called u5_dataset which the combination of 
Darwin, NIH, JSRT, MC, and  SH datasets

image_paths : the paths of the image source
model_paths : path of model 

load model :
this is used for loading the model and calling the deeplab V3 plus architecture

save output image :
this is used for saving the segmented masks in the given dir


'''

import os
import torch
import argparse
import cv2
from tqdm import tqdm 
from scipy.special import softmax
import numpy as np
from cropping_tool.modeling.deeplab import DeepLab
from cropping_tool.dataloaders import make_data_loader
from cropping_tool.modeling.sync_batchnorm.replicate import patch_replication_callback

class Segment():
        def __init__(self,image_paths,model_paths):
                self.model_paths = model_paths
                # bundel the feature in agrs
                parser = argparse.ArgumentParser(description="Inference For Best Model")
                parser.add_argument('--batch_size', type=int, default=1)
                parser.add_argument('--paths', type=str, default=image_paths)        
                parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training')
                parser.add_argument('--gpu-ids', type=str, default='0',
                        help='use which gpu to train, must be a \
                        comma-separated list of integers only (default=0)')
                parser.add_argument('--size', type=int, default=513,
                        help='image size')
                self.args = parser.parse_args()
                self.kwargs = {'num_workers': 4, 'pin_memory': True}
                self.data_loader = make_data_loader(self.args, **self.kwargs)

                # model loading function
                self.load_model()

        def load_model(self):

                # Model paths     
                LOAD_PATH_MODEL = f'{self.model_paths}' 

                # Check the folder dir or create dir
                if os.path.isdir('./segment_mask') is False:         
                        os.mkdir('./segment_mask')

                paths = './segment_mask\\'

                # Deeplab model
                model = DeepLab(num_classes=2,
                        backbone='resnet',
                        output_stride=16,
                        sync_bn=False,
                        freeze_bn=False)

                # Check the gpu available or not
                self.args.cuda = not self.args.no_cuda and torch.cuda.is_available()
                if self.args.cuda:
                        try:
                                self.args.gpu_ids = [int(s) for s in self.args.gpu_ids.split(',')]
                        except ValueError:
                                raise ValueError('Argument --gpu_ids must be a comma-separated list of integers only')
                


                # Save output function
                self.save_output_images(LOAD_PATH_MODEL,model,self.data_loader,paths,self.args.paths)
        

        def save_output_images(self,LOAD_PATH_MODEL, model, test_loader, SAVE_PATH_MODEL_OUTPUT,gt_paths):
                  
                model = torch.nn.DataParallel(model, device_ids=[0])
                patch_replication_callback(model)
                model = model.cuda()
                checkpoint = torch.load(LOAD_PATH_MODEL)           
                model.module.load_state_dict(checkpoint['state_dict'])
                model.eval()
                tbar = tqdm(test_loader, desc='\r')
                for i, sample in enumerate(tbar):
                        image = sample['image'] 
                        image_names = sample['image_name']  
                        image = image.cuda()
                        with torch.no_grad():
                                output = model(image)
                                output = output.data.cpu().numpy()  
                        pred = output[0,:,:,:]
                        pred = softmax(pred, axis=0)
                        pred = np.argmax(pred, axis= 0)
                        name ,_,_ = image_names[0].partition('.')
                        
                        # read the image and check the image height and width
                        img = cv2.imread(f"{gt_paths}\\{image_names[0]}")
                        h,w,c = img.shape 

                        # print the segmented image without resize
                        cv2.imwrite(SAVE_PATH_MODEL_OUTPUT+'\\' + name+'.png' , pred, [cv2.IMWRITE_PNG_BILEVEL, 1])
                        preds = cv2.imread(f"{SAVE_PATH_MODEL_OUTPUT}\\{name}.png") 
                        resized = cv2.resize(preds, (w, h), 0, 0, interpolation = cv2.INTER_NEAREST)
                        gray_image = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                        
                        # print the image with resized
                        cv2.imwrite(SAVE_PATH_MODEL_OUTPUT+'\\' + name+'.png' ,gray_image,[cv2.IMWRITE_PNG_BILEVEL, 1])


