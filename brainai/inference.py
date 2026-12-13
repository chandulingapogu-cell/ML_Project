import numpy as np
import torch
from torch.nn import functional as F
from .data import preprocess
from .model import CLASSES

def predict(model,image):
    model.eval(); x=preprocess(image).unsqueeze(0).to(next(model.parameters()).device)
    with torch.enable_grad():
        features=model.features(x); logits=model.classifier(features)
        probs=logits.softmax(1).detach().cpu().numpy()[0]; idx=int(probs.argmax())
        grad=torch.autograd.grad(logits[0,idx],features)[0]
        cam=(grad.mean((2,3),keepdim=True)*features).sum(1,keepdim=True).relu()
        cam=F.interpolate(cam,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy()
        cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8)
    return {'class':CLASSES[idx],'index':idx,'scores':{c:float(p) for c,p in zip(CLASSES,probs)},'heatmap':cam,'image':x[0,0].cpu().numpy()}
