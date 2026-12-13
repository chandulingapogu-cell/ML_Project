from pathlib import Path
import hashlib,csv
import numpy as np
from PIL import Image,ImageOps
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from .model import CLASSES,SIZE
ROOT=Path(__file__).resolve().parents[1]
EXTS={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
def preprocess(im):
    im=ImageOps.exif_transpose(im).convert('L').resize((SIZE,SIZE),Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(im,dtype=np.float32)/255).unsqueeze(0)
class MRIDataset(Dataset):
    def __init__(self,rows,augment=False): self.rows=rows; self.augment=augment
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        p,y=self.rows[i]
        with Image.open(p) as im: x=preprocess(im)
        if self.augment:
            if torch.rand(())<.5: x=x.flip(-1)
            x=(x*(.9+.2*torch.rand(()))).clamp(0,1)
        return x,y
def scan(folder):
    rows=[]
    for i,c in enumerate(CLASSES):
        fs=sorted(p for p in (folder/c).rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
        if not fs: raise ValueError(f'Missing images: {folder/c}')
        rows.extend((p,i) for p in fs)
    return rows
def splits(root,seed=42):
    train=scan(root/'Training'); test=scan(root/'Testing'); val=scan(root/'Validation') if (root/'Validation').exists() else None
    seen={}; clean={}; duplicates=0; conflicts=0
    for name,rows in [('test',test),('val',val or []),('train',train)]:
        clean[name]=[]
        for p,y in rows:
            with Image.open(p) as im: h=hashlib.sha256(preprocess(im).numpy().tobytes()).hexdigest()
            if h in seen:
                duplicates+=1; conflicts+=int(seen[h]!=y); continue
            seen[h]=y; clean[name].append((p,y))
    train,test=clean['train'],clean['test']
    if val is None: train,val=train_test_split(train,test_size=.15,random_state=seed,stratify=[y for _,y in train])
    else: val=clean['val']
    for name,rows in [('train',train),('val',val),('test',test)]:
        if len(set(y for _,y in rows))!=4: raise ValueError(f'Missing class in {name}')
    print(f'Train={len(train)} validation={len(val)} test={len(test)}; duplicate images skipped={duplicates}, label conflicts among skipped={conflicts}')
    return train,val,test
def save_manifest(path,groups,root):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['split','path','label'])
        for name,rows in zip(('train','val','test'),groups):
            for p,y in rows: w.writerow([name,p.relative_to(root).as_posix(),CLASSES[y]])
def read_manifest(path,root,split):
    with open(path,newline='',encoding='utf-8') as f: return [(root/r['path'],CLASSES.index(r['label'])) for r in csv.DictReader(f) if r['split']==split]
