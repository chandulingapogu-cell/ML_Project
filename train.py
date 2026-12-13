import argparse,csv,random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from brainai.model import BrainCNN,CLASSES,SIZE
from brainai.data import ROOT,MRIDataset,splits,save_manifest
def epoch(model,loader,device,opt=None):
    model.train(opt is not None); total=correct=0; loss_sum=0.
    with torch.set_grad_enabled(opt is not None):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if opt: opt.zero_grad(set_to_none=True)
            out=model(x); loss=nn.functional.cross_entropy(out,y)
            if opt: loss.backward(); opt.step()
            total+=len(y); correct+=(out.argmax(1)==y).sum().item(); loss_sum+=loss.item()*len(y)
    return loss_sum/total,correct/total
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['synthetic','real'],default='synthetic'); p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=32); p.add_argument('--lr',type=float,default=.001); p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=2); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); a=p.parse_args()
    if min(a.epochs,a.batch_size,a.threads)<1 or a.lr<=0: p.error('Positive numeric parameters required.')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable.')
    root=ROOT/'data'/a.dataset; out=ROOT/'artifacts'/a.dataset; out.mkdir(parents=True,exist_ok=True)
    groups=splits(root,a.seed);
    for name in ('metrics.json','predictions.csv','confusion_matrix.png'):
        (out/name).unlink(missing_ok=True)
    save_manifest(out/'split_manifest.csv',groups,root); tr,va,_=groups
    tl=DataLoader(MRIDataset(tr,True),batch_size=a.batch_size,shuffle=True); vl=DataLoader(MRIDataset(va),batch_size=a.batch_size)
    model=BrainCNN().to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); best=float('inf')
    with open(out/'history.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','train_loss','train_accuracy','val_loss','val_accuracy'])
        for i in range(1,a.epochs+1):
            l,acc=epoch(model,tl,device,opt); v,va=epoch(model,vl,device)
            w.writerow([i,l,acc,v,va]); f.flush(); print(f'Epoch {i:02d}: train loss={l:.4f} acc={acc:.3f}; val loss={v:.4f} acc={va:.3f}',flush=True)
            if v<best:
                best=v; torch.save({'state_dict':model.state_dict(),'classes':list(CLASSES),'image_size':SIZE,'dataset':a.dataset,'epoch':i,'val_loss':v,'seed':a.seed},out/'model.pt')
    print('Best checkpoint:',out/'model.pt')
if __name__=='__main__': main()
