
import os
import glob
from PIL import Image
import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms
from cropping_tool.dataloaders import custom_transforms as tr


class u5dataset(Dataset):

    NUM_CLASSES = 2

    def __init__(self, args):    
        self.args = args
        self.im_ids = []
        self.images = []

        for i in os.listdir(self.args.paths):
            # logic
            _image = os.path.join(self.args.paths, i)
            self.im_ids.append(i)
            self.images.append(_image)

        
 


    def __len__(self):
        return len(self.images)


    def __getitem__(self, index):

        _img, _image_id = self._make_img_gt_point_pair(index)
        sample = {'image': _img }
        a = self.transform_test(sample)
        a['image_name']= _image_id
        return a


    def _make_img_gt_point_pair(self, index):
        _img = Image.open(self.images[index]).convert('RGB')       
        _image_id = self.im_ids[index]
        return _img, _image_id


    def transform_test(self, sample):

        composed_transforms = transforms.Compose([
            tr.Resize(size=self.args.size),
            tr.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            tr.ToTensor()])
        return composed_transforms(sample)


