import argparse,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from brainai.model import CLASSES,SIZE
from brainai.data import ROOT,scan
DATASET='masoudnickparvar/brain-tumor-mri-dataset'
def synthetic_image(rng,label):
    y,x=np.mgrid[-1:1:complex(0,SIZE),-1:1:complex(0,SIZE)]
    x=x-rng.uniform(-.04,.04); y=y-rng.uniform(-.04,.04)
    r=(x/.76)**2+(y/.89)**2; brain=r<1
    field=gaussian_filter(rng.normal(size=(SIZE,SIZE)),2)
    im=(.37+.13*(1-r)+.09*np.cos(22*x+2*np.sin(11*y))*np.cos(17*y)+field*.5)*brain
    im+=.19*((r>.93)&(r<1.04))
    for side in (-1,1): im[((x-side*.11)/.075)**2+((y+.04)/.22)**2<1]*=.45
    if label!='notumor':
        if label=='glioma': cx=rng.choice([-1,1])*rng.uniform(.26,.41); cy=rng.uniform(-.35,.1); a,b=.19,.16
        elif label=='meningioma': cx=rng.choice([-1,1])*rng.uniform(.52,.60); cy=rng.uniform(-.34,.18); a,b=.13,.21
        else: cx=rng.uniform(-.08,.08); cy=rng.uniform(.39,.53); a,b=.15,.12
        a*=rng.uniform(.8,1.2); b*=rng.uniform(.8,1.2); q=((x-cx)/a)**2+((y-cy)/b)**2
        if label=='glioma': q*=1+.24*np.sin(19*x+9*y)
        im+=rng.uniform(.38,.62)*np.exp(-q*1.4)*brain
    im=gaussian_filter(im,.55)+rng.normal(0,.023,im.shape)
    return (np.clip(im,0,1)*255).astype('uint8')
def make_synthetic(root):
    rng=np.random.default_rng(2026)
    for split,n in [('Training',120),('Validation',30),('Testing',40)]:
        for label in CLASSES:
            folder=root/split/label; folder.mkdir(parents=True,exist_ok=True)
            for i in range(n): Image.fromarray(synthetic_image(rng,label)).save(folder/f'{i:03d}.png')
    print('Generated 760 artificial MRI-like images; not patient scans.')
def copy_real(source,dest):
    source=Path(source).resolve(); dest=Path(dest).resolve()
    candidates=[source]+sorted(p for p in source.rglob('*') if p.is_dir() and (p/'Training').is_dir())
    base=next((p for p in candidates if (p/'Training').is_dir() and (p/'Testing').is_dir()),None)
    if base is None: raise ValueError('Expected Training/ and Testing/ folders with four class subfolders.')
    for split in ('Training','Testing'): scan(base/split)
    if base==dest: print('Dataset already in place.'); return
    if dest.exists(): raise FileExistsError(f'{dest} already exists; move it before replacing.')
    for split in ('Training','Testing'): shutil.copytree(base/split,dest/split)
    print('Copied dataset to',dest)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['synthetic','real'],required=True); p.add_argument('--source',type=Path); a=p.parse_args(); dest=ROOT/'data'/a.dataset
    if a.dataset=='synthetic': make_synthetic(dest)
    else:
        if a.source: source=a.source
        else:
            import kagglehub
            source=kagglehub.dataset_download(DATASET)
        copy_real(source,dest)
if __name__=='__main__': main()
