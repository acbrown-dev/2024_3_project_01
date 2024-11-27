from torch.utils.data import random_split
import torch
def split_dataset(dataset):
    '''Splits the dataset into training, validation and test sets. Returns three datasets. If we use this every time on the same dataset, we will get the same split. Should
    still log what file a model was trained on, so that we can reproduce the results.'''
    torch.manual_seed(42)
    train_size = int(0.7*len(dataset))
    val_size = int(0.15*len(dataset))
    test_size = int(0.15*len(dataset))
    train_set, validation_set, test_set = random_split(dataset, [train_size, val_size, test_size])
    torch.manual_seed(torch.initial_seed())
    return train_set, validation_set, test_set