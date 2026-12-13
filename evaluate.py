import argparse,json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report,confusion_matrix,ConfusionMatrixDisplay,accuracy_score,roc_auc_score
from brainai.model import load_model,CLASSES
from brainai.data import ROOT,MRIDataset,read_manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['synthetic','real'],default='synthetic'); a=p.parse_args()
    torch.set_num_threads(2); out=ROOT/'artifacts'/a.dataset
    model,ck=load_model(out/'model.pt'); rows=read_manifest(out/'split_manifest.csv',ROOT/'data'/a.dataset,'test')
    y=[]; scores=[]
    with torch.inference_mode():
        for x,t in DataLoader(MRIDataset(rows),batch_size=32):
            y.extend(t.tolist()); scores.extend(model(x).softmax(1).tolist())
    import numpy as np
    pred=np.argmax(scores,axis=1); cm=confusion_matrix(y,pred,labels=range(4)); binary=confusion_matrix(np.array(y)!=2,pred!=2,labels=[False,True]); tn,fp,fn,tp=binary.ravel()
    report=classification_report(y,pred,labels=range(4),target_names=CLASSES,output_dict=True,zero_division=0)
    result={'dataset':a.dataset,'checkpoint_epoch':ck['epoch'],'test_images':len(y),'accuracy':accuracy_score(y,pred),'macro_f1':report['macro avg']['f1-score'],'macro_ovr_auc':roc_auc_score(y,scores,multi_class='ovr',average='macro'),'tumor_sensitivity':float(tp/max(tp+fn,1)),'tumor_specificity':float(tn/max(tn+fp,1)),'confusion_matrix':cm.tolist(),'classification_report':report}
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    with open(out/'predictions.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['image','true','predicted',*CLASSES]); w.writerows([str(path.relative_to(ROOT/'data'/a.dataset)),CLASSES[t],CLASSES[z],*s] for (path,_),t,z,s in zip(rows,y,pred,scores))
    fig,ax=plt.subplots(figsize=(6,5)); ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(ax=ax,cmap='Blues',colorbar=False,xticks_rotation=30); ax.set_title(f'{a.dataset.title()} held-out test images'); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=150); plt.close(fig)
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
