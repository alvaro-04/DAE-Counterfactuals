import os
from io import BytesIO
from pathlib import Path

from torch.utils.data import Dataset
import torch
import pandas as pd

import monai

import torchvision.transforms.functional as Ftrans

class CropMaskByLabel(monai.transforms.Transform):
    def __init__(self, mask_key='mask', label_key='label', label_lambda_func=lambda x:x):
        super().__init__()
        self.mask_key = mask_key
        self.label_key = label_key
        self.label_lambda_func = label_lambda_func

    def __call__(self, data):
        d = dict(data)

        mask = d[self.mask_key]
        label = self.label_lambda_func(d[self.label_key])
        d[self.mask_key] = (mask == label).astype(mask.dtype)

        assert d[self.mask_key].sum(), "patient %d, label %d" % (d['patient'], label)
        
        return d

class AssertEmptyImaged(monai.transforms.Transform):
    def __init__(self):
        super().__init__()
    def __call__(self, data):
        d = dict(data)

        assert d["image"].size()[-1], "patient %d, label %d, %s, %s" % (d['patient'], d['ivd_label'], str(d["image"].size()), str(d["mask"].size()))
        
        return d

class SubsetDataset(Dataset):
    def __init__(self, dataset, size):
        assert len(dataset) >= size
        self.dataset = dataset
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        assert index < self.size
        return self.dataset[index]