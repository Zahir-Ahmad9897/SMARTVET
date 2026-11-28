import numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset

QUAL = {"good": 0, "fair": 1, "poor": 2}

def transforms(size=320, train=False, encoder_cfg=None):
    import torchvision.transforms as T
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    aug = [T.RandomResizedCrop(size, scale=(0.6, 1)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2)] if train \
        else [T.Resize(size), T.CenterCrop(size)]
    return T.Compose(aug + [T.ToTensor(), T.Normalize(mean, std)])

class ImgDS(Dataset):
    def __init__(self, df, classes, signs=None, tf=None, control=None):
        self.df, self.tf, self.control = df.reset_index(drop=True), tf, control
        self.y = df.disease.map({c: i for i, c in enumerate(classes)}).values
        self.s = signs if signs is not None else np.zeros((len(df), 1), np.int64)
        self.q = df.image_quality.map(QUAL).fillna(-100).astype(int).values
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        im = Image.open(self.df.path[i]).convert("RGB")
        x = self.tf(im)
        if self.control == "grey": x = torch.zeros_like(x)
        elif self.control == "shuffle":
            c, h, w = x.shape; x = x.reshape(c, -1)[:, torch.randperm(h * w)].reshape(c, h, w)
        return x, int(self.y[i]), torch.as_tensor(self.s[i]), int(self.q[i])
