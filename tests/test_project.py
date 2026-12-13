import numpy as np
import torch
from PIL import Image
from brainai.model import BrainCNN,CLASSES,load_model
from brainai.data import ROOT,preprocess,read_manifest,MRIDataset
from brainai.inference import predict
from prepare_data import synthetic_image

torch.set_num_threads(2)

def test_preprocessing():
    x=preprocess(Image.new('RGB',(100,70),'white')); assert x.shape==(1,96,96) and x.min()==1

def test_model_forward():
    assert BrainCNN()(torch.zeros(2,1,96,96)).shape==(2,4)

def test_generator():
    for label in CLASSES:
        x=synthetic_image(np.random.default_rng(42),label); assert x.shape==(96,96) and x.dtype==np.uint8

def test_manifest():
    root=ROOT/'data'/'synthetic'; path=ROOT/'artifacts'/'synthetic'/'split_manifest.csv'; sets=[read_manifest(path,root,k) for k in ['train','val','test']]
    assert list(map(len,sets))==[480,120,160]; assert len(set(p for rows in sets for p,_ in rows))==760
    x,y=MRIDataset(sets[0])[0]; assert x.shape==(1,96,96) and 0<=y<4

def test_checkpoint_and_gradcam():
    model,ck=load_model(ROOT/'artifacts'/'synthetic'/'model.pt'); assert ck['dataset']=='synthetic'
    with Image.open(ROOT/'data'/'synthetic'/'Testing'/'glioma'/'000.png') as im: r=predict(model,im)
    assert abs(sum(r['scores'].values())-1)<1e-5 and r['class'] in CLASSES
    assert r['heatmap'].shape==(96,96) and np.isfinite(r['heatmap']).all() and r['heatmap'].min()>=0 and r['heatmap'].max()<=1

def test_real_copy_layout(tmp_path):
    from prepare_data import copy_real
    src=tmp_path/'download'; dest=tmp_path/'out'
    for split in ['Training','Testing']:
        for label in CLASSES:
            folder=src/split/label; folder.mkdir(parents=True); Image.new('L',(32,32)).save(folder/'sample.png')
    copy_real(src,dest); assert len(list(dest.rglob('*.png')))==8
