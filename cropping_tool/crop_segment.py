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
import csv
from tqdm import tqdm 
from scipy.special import softmax
import numpy as np
from cropping_tool.modeling.deeplab import DeepLab
from cropping_tool.dataloaders import make_data_loader
from cropping_tool.modeling.sync_batchnorm.replicate import patch_replication_callback

class Crop_Segment():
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

# function to load the model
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
                

                header = ["Name","start_x_cordinate","start_y_cordinate","end_x_cordinate","end_y_cordinate"]
                name_csv_file = 'lungs_coordinate.csv' 
                with open(f'{name_csv_file}', 'w', encoding='UTF8',newline='') as f:
                        # create the csv writer
                        writer = csv.writer(f)
                        writer.writerow(header)
                # Save output function
                self.save_output_images(LOAD_PATH_MODEL,model,self.data_loader,paths,self.args.paths,name_csv_file)
        

# Function to save the segmented images in 1 bit format
        def save_output_images(self,LOAD_PATH_MODEL, model, test_loader, SAVE_PATH_MODEL_OUTPUT,gt_paths,csv_name):
                  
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
                        img_lung = cv2.imread(f"{gt_paths}\\{image_names[0]}")
                        height,width,c = img_lung.shape 

                        # print the segmented image without resize
                        cv2.imwrite(SAVE_PATH_MODEL_OUTPUT+'\\' + name+'.png' , pred, [cv2.IMWRITE_PNG_BILEVEL, 1])
                        preds = cv2.imread(f"{SAVE_PATH_MODEL_OUTPUT}\\{name}.png") 
                        resized = cv2.resize(preds, (width, height), 0, 0, interpolation = cv2.INTER_NEAREST)
                        gray_image = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                        
                        # print the image with resized
                        cv2.imwrite(SAVE_PATH_MODEL_OUTPUT+'\\' + name+'.png' ,gray_image,[cv2.IMWRITE_PNG_BILEVEL, 1])
                        
                        # check the folder exist or not 
                        if os.path.isdir('./cropped_image') is False:
                                os.mkdir('./cropped_image')

                        paths_cropped = './cropped_image\\'
                        
                        # 1. Post processing

                        # taking the big or large component from the segmented mask
                        img_cropped = cv2.imread(f"{SAVE_PATH_MODEL_OUTPUT}\\{name}.png") 
                        gray_cropped = cv2.cvtColor(img_cropped , cv2.COLOR_BGR2GRAY)
                        nb_components, output, stats, _ = cv2.connectedComponentsWithStats(gray_cropped)
                        sizes = stats[:, -1]
                        new_dict ={}


                        for i in range(1,nb_components):
                                new_dict[f'{i}'] = sizes[i]
                        num_component = len(new_dict)

                        # this try and catch the single and zero component and find only two large components
                        try:
                                if num_component == 1:
                                        txt = open(f'./one_component.txt','a')
                                        txt.write(str(name)+'\n')
                                        txt.close()
                                else:                    
                                        max_key = max(new_dict, key=new_dict.get)
                                        img2 = np.zeros(output.shape)
                                        img2[output==int(max_key)] = 255
                                        new_dict.pop(max_key)
                                        sec_max_key = max(new_dict, key=new_dict.get)
                                        img3 = np.zeros(output.shape)
                                        img3[output==int(sec_max_key)] = 255
                                        img4=img2+img3
                                        cv2.imwrite(f"{SAVE_PATH_MODEL_OUTPUT}\\{name}.png", img4, [cv2.IMWRITE_PNG_BILEVEL, 1]) 
                        except:
                                txt = open(f'./zero_component.txt','a')
                                txt.write(str(name)+'\n')
                                txt.close()

                        # Next processing part 
                        # For cropping the pre processed image

                        mask_img = cv2.imread(f'{SAVE_PATH_MODEL_OUTPUT}\\{name}.png')
                        gray = cv2.cvtColor(mask_img , cv2.COLOR_BGR2GRAY)
                        new_dic={}
                        output= cv2.connectedComponentsWithStats(gray)
                        nb_components, output, stats,centroid = output
                        for i in range(1,nb_components):
                                x = stats[i, cv2.CC_STAT_LEFT]
                                y = stats[i, cv2.CC_STAT_TOP]
                                w = stats[i, cv2.CC_STAT_WIDTH]
                                h = stats[i, cv2.CC_STAT_HEIGHT]
                                area = stats[i, cv2.CC_STAT_AREA]
                                (cX, cY) = centroid[i]
                                new_dic[f'x{i}'] = x
                                new_dic[f'y{i}'] = y
                                new_dic[f'w{i}'] = w
                                new_dic[f'h{i}'] = h
                                new_dic[f'A{i}'] = area
                                new_dic[f'cx{i}'] = cX
                                new_dic[f'cy{i}'] = cY

                        # left or right lungs
                        left_lungs={}
                        right_lungs={}          

                        # Separate the left and right lungs     
                        if new_dic['x1']<new_dic['x2']:
                                left_lungs[f'x'] = new_dic['x1']
                                left_lungs[f'y'] = new_dic['y1']
                                left_lungs[f'w'] = new_dic['w1']
                                left_lungs[f'h'] = new_dic['h1']
                                left_lungs[f'A'] = new_dic['A1']
                                left_lungs[f'cx'] = int(new_dic['cx1']//1)

                        else:
                                left_lungs[f'x'] = new_dic['x2']
                                left_lungs[f'y'] = new_dic['y2']
                                left_lungs[f'w'] = new_dic['w2']
                                left_lungs[f'h'] = new_dic['h2']
                                left_lungs[f'A'] = new_dic['A2']
                                left_lungs[f'cx'] = int(new_dic['cx2']//1)

                        if new_dic['x1'] > new_dic['x2']:
                                right_lungs[f'x'] = new_dic['x1']
                                right_lungs[f'y'] = new_dic['y1']
                                right_lungs[f'w'] = new_dic['w1']
                                right_lungs[f'h'] = new_dic['h1']
                                right_lungs[f'A'] = new_dic['A1']
                                right_lungs[f'cx'] = int(new_dic['cx1']//1)

                        else:
                                right_lungs[f'x'] = new_dic['x2']
                                right_lungs[f'y'] = new_dic['y2']
                                right_lungs[f'w'] = new_dic['w2']
                                right_lungs[f'h'] = new_dic['h2']
                                right_lungs[f'A'] = new_dic['A2']
                                right_lungs[f'cx'] = int(new_dic['cx2']//1)

                        # Check for the largest part
                        y1 =left_lungs['y'] if left_lungs['y'] < right_lungs['y'] else right_lungs['y']
                        width_largest =left_lungs['w'] if left_lungs['w'] > right_lungs['w'] else right_lungs['w']
                        height_largest =left_lungs['h'] if left_lungs['h'] > right_lungs['h'] else right_lungs['h']

                        # Check for the each large part and save the cropped image
                        if left_lungs['A']>right_lungs['A']:
                                if right_lungs['cx']+(width_largest//2) > width:
                                        crop_img = img_lung[y1:y1+height_largest, left_lungs['x']:width]
                                        cv2.imwrite(f"{paths_cropped}\\{name}.png", crop_img)
                                        data=[name,left_lungs['x'],y1,width,y1+height_largest]
                                        with open(f'{csv_name}', 'a', encoding='UTF8',newline='') as f:
                                                writer = csv.writer(f)
                                                writer.writerow(data)
                                else:
                                        crop_img = img_lung[y1:y1+height_largest, left_lungs['x']:right_lungs['cx']+(width_largest//2)]
                                        cv2.imwrite(f"{paths_cropped}\\{name}.png", crop_img)
                                        data=[name,left_lungs['x'],y1,right_lungs['cx']+(width_largest//2),y1+height_largest]
                                        with open(f'{csv_name}', 'a', encoding='UTF8',newline='') as f:
                                                writer = csv.writer(f)
                                                writer.writerow(data)
                        else:

                                if left_lungs['cx']-(width_largest//2) < 0:
                                        crop_img = img_lung[y1:y1+height_largest, 0:right_lungs['x']+width_largest]
                                        cv2.imwrite(f"{paths_cropped}\\{name}.png", crop_img)
                                        data=[name,0,y1,right_lungs['x']+width_largest,y1+height_largest]
                                        with open(f'{csv_name}', 'a', encoding='UTF8',newline='') as f:
                                                writer = csv.writer(f)
                                                writer.writerow(data)


                                else:
                                        crop_img = img_lung[y1:y1+height_largest, left_lungs['cx']-(width_largest//2):right_lungs['x']+width_largest]
                                        cv2.imwrite(f"{paths_cropped}\\{name}.png", crop_img)
                                        data=[name,left_lungs['cx']-(width_largest//2),y1,right_lungs['x']+width_largest,y1+height_largest]
                                        with open(f'{csv_name}', 'a', encoding='UTF8',newline='') as f:
                                                writer = csv.writer(f)
                                                writer.writerow(data)


