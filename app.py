import json,io
from pathlib import Path
import pandas as pd
import torch
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
from brainai.data import ROOT,scan
from brainai.model import CLASSES,DISPLAY,load_model
from brainai.inference import predict
st.set_page_config(page_title='NeuroVision | MRI Research',page_icon='🧠',layout='wide')
torch.set_num_threads(2)
st.title('NeuroVision — Brain MRI Research')
st.caption('Deep learning • 4-class CNN • Grad-CAM explainability')
st.warning('Educational research only. Not a diagnosis, screening tool, or medical device. Never use predictions to make clinical decisions.')
options=[x for x in ('synthetic','real') if (ROOT/'artifacts'/x/'model.pt').exists()]
if not options: st.error('No checkpoint. Run train.py first.'); st.stop()
mode=st.sidebar.selectbox('Model / dataset',options,format_func=lambda x:'Synthetic demonstration (not real MRI)' if x=='synthetic' else 'Real MRI research model')
out=ROOT/'artifacts'/mode
@st.cache_resource
def cached_model(path,mtime): return load_model(path)
model,ck=cached_model(str(out/'model.pt'),(out/'model.pt').stat().st_mtime)
st.sidebar.write(f'Best validation checkpoint: epoch {ck["epoch"]}')
if mode=='synthetic': st.info('Demo model trained exclusively on generated patterns. Only bundled synthetic images can be selected. Train the real dataset model to enable research image uploads.')
tab1,tab2,tab3=st.tabs(['Analyze image','Evaluation dashboard','About & limitations'])
with tab1:
    samples=scan(ROOT/'data'/mode/'Testing') if (ROOT/'data'/mode/'Testing').exists() else []
    sources=(['Dataset sample'] if samples else [])+(['Upload de-identified research image'] if mode=='real' else [])
    if not sources: st.error('No test images available.'); st.stop()
    src=st.radio('Image source',sources,horizontal=True); im=None; actual=None
    if src=='Dataset sample':
        label=st.selectbox('Sample category',CLASSES,format_func=lambda x:DISPLAY[CLASSES.index(x)])
        subset=[p for p,y in samples if CLASSES[y]==label]; path=st.selectbox('Sample image',subset,format_func=lambda p:p.name)
        with Image.open(path) as f: im=f.copy()
        actual=label
    else:
        f=st.file_uploader('2D grayscale MRI image (PNG/JPG)',type=['png','jpg','jpeg'])
        if f:
            if f.size>20*1024*1024: st.error('Maximum upload size: 20 MB.')
            else:
                try:
                    with Image.open(f) as src_image:
                        if src_image.width*src_image.height>16_000_000: raise ValueError('Image too large')
                        im=src_image.copy()
                except Exception as e: st.error(f'Unable to read image: {e}')
    if im is not None:
        left,right=st.columns([1,2]); left.image(im,caption='Selected image',width=280)
        if actual: left.caption('Dataset label: '+actual)
        if st.button('Analyze image',type='primary'):
            with st.spinner('Running CNN and Grad-CAM...'): result=predict(model,im)
            right.subheader('Model output: '+DISPLAY[result['index']]); right.metric('Top softmax score (not calibrated)',f'{max(result["scores"].values()):.1%}')
            if max(result['scores'].values())<.65: right.info('Low model score; output is uncertain. The threshold is illustrative, not clinically validated.')
            right.bar_chart(pd.DataFrame({'Score':result['scores']}))
            fig,ax=plt.subplots(1,2,figsize=(8,4)); ax[0].imshow(result['image'],cmap='gray'); ax[0].set_title('Preprocessed input'); ax[1].imshow(result['image'],cmap='gray'); ax[1].imshow(result['heatmap'],cmap='jet',alpha=.4,vmin=0,vmax=1); ax[1].set_title('Grad-CAM overlay')
            for a in ax: a.axis('off')
            st.pyplot(fig); plt.close(fig); st.caption('Heatmap shows model-sensitive regions, not tumor boundaries or confirmed pathology.')
            summary={'model_dataset':mode,'predicted_dataset_class':result['class'],'softmax_scores':result['scores'],'reference_label':actual,'warning':'Research only; not clinical diagnosis.'}
            st.download_button('Download research result (JSON)',json.dumps(summary,indent=2),'research_result.json','application/json')
with tab2:
    if (out/'history.csv').exists():
        h=pd.read_csv(out/'history.csv').set_index('epoch'); st.subheader('Training / validation accuracy'); st.line_chart(h[['train_accuracy','val_accuracy']]); st.subheader('Loss'); st.line_chart(h[['train_loss','val_loss']])
    if (out/'metrics.json').exists():
        m=json.loads((out/'metrics.json').read_text()); st.subheader(f'{mode.title()} held-out evaluation'); cols=st.columns(4)
        for col,label,key in zip(cols,['Accuracy','Macro F1','Tumor sensitivity','Tumor specificity'],['accuracy','macro_f1','tumor_sensitivity','tumor_specificity']): col.metric(label,f'{m[key]:.1%}')
        st.caption(f'{m["test_images"]} test images. Image-level metrics, not clinical validation.')
        st.image(str(out/'confusion_matrix.png')); st.dataframe(pd.DataFrame(m['classification_report']).T)
        st.download_button('Download evaluation CSV',(out/'predictions.csv').read_bytes(),'predictions.csv','text/csv')
    else: st.info('Run evaluate.py --dataset '+mode+' to generate held-out metrics.')
with tab3:
    st.markdown('''### Workflow\n96×96 grayscale → CNN → four softmax scores → Grad-CAM.\n\n### Limitations\n- Synthetic data does not resemble the full clinical variability of MRI.\n- Real dataset uses image-level splits, not verified patient-level separation. Exact duplicates are filtered; near duplicates may remain.\n- No DICOM, 3D volume, segmentation, tumor grading, prognosis or treatment recommendation.\n- Softmax scores are not calibrated probabilities. Heatmaps do not establish medical findings.\n- Do not upload identifying patient data. No clinical validation has been performed.\n\n[Public dataset source](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)''')
