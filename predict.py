import argparse,json
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from brainai.model import load_model
from brainai.inference import predict
from brainai.data import ROOT

def main():
    p=argparse.ArgumentParser(); p.add_argument('image',type=Path); p.add_argument('--dataset',choices=['real','synthetic'],default='synthetic'); p.add_argument('--output',type=Path,default=Path('prediction.png')); a=p.parse_args()
    if a.dataset=='synthetic' and not a.image.resolve().is_relative_to((ROOT/'data'/'synthetic').resolve()): p.error('Synthetic model only supports included generated samples; train real model for research uploads.')
    m,_=load_model(ROOT/'artifacts'/a.dataset/'model.pt')
    with Image.open(a.image) as im: r=predict(m,im)
    fig,axes=plt.subplots(1,2,figsize=(7,4)); axes[0].imshow(r['image'],cmap='gray'); axes[0].set_title('Input (resized)'); axes[1].imshow(r['image'],cmap='gray'); axes[1].imshow(r['heatmap'],cmap='jet',alpha=.4,vmin=0,vmax=1); axes[1].set_title('Grad-CAM (not segmentation)');
    for ax in axes: ax.axis('off')
    fig.tight_layout(); fig.savefig(a.output); plt.close(fig)
    print(json.dumps({'dataset':a.dataset,'class':r['class'],'scores':r['scores'],'warning':'Research only; not clinical diagnosis.'},indent=2))
if __name__=='__main__': main()
