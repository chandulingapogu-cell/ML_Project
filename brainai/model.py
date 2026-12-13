import torch
from torch import nn
CLASSES=('glioma','meningioma','notumor','pituitary')
DISPLAY=('Glioma','Meningioma','No tumor (dataset label)','Pituitary tumor')
SIZE=96
class BrainCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,64,3,padding=1),nn.ReLU())
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(1024,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,4))
    def forward(self,x): return self.classifier(self.features(x))
def load_model(path,device='cpu'):
    ck=torch.load(path,map_location=device,weights_only=True)
    if tuple(ck['classes'])!=CLASSES or ck['image_size']!=SIZE: raise ValueError('Incompatible model')
    m=BrainCNN().to(device); m.load_state_dict(ck['state_dict']); m.eval(); return m,ck
