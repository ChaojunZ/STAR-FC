import scipy.io
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from random import shuffle
import numpy as np
from torch import tensor, float32, save, load
import pandas as pd
import torch


class Dataset(Dataset):
    def __init__(self, k_fold=None):
        super().__init__()
        
        site = scipy.io.loadmat('data/path')
        

        bold = site['aal'].squeeze() 
        labels = site['lab'].squeeze() 
        sample = len(bold) 
        numbers = list(range(sample))

        
        self.timeseries_dict = {}
        for i in numbers:
            data = bold[i]  
         
            self.timeseries_dict[i] = data.transpose(1, 0)

        self.full_subject_list = numbers
        
        
        y = labels.tolist()
        
        self.behavioral_dict = dict(zip(numbers, y))
        self.full_label_list = [self.behavioral_dict[i] for i in self.full_subject_list]

        
        self.k = None
        self.k_fold = None
        if k_fold is None:
            self.subject_list = self.full_subject_list
        else:
            self.k_fold = StratifiedKFold(k_fold, shuffle=True, random_state=0)
            self.subject_list = self.full_subject_list

    def __len__(self):
        return len(self.subject_list)

    def __getitem__(self, idx):
        subject = self.subject_list[idx] if self.k is not None else self.full_subject_list[idx]

        timeseries = self.timeseries_dict[subject]
        timeseries = (timeseries - np.mean(timeseries, axis=0, keepdims=True)) \
                     / np.std(timeseries, axis=0, keepdims=True)

        label = self.behavioral_dict[int(subject)]

        if label == 0:
            label = tensor(0)
        elif label == 1:
            label = tensor(1)
        else:
            raise ValueError(f"Unexpected label: {label}")

        return {
            'id': subject,
            'timeseries': tensor(timeseries, dtype=float32),
            'label': label
        }