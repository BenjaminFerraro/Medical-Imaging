"""Group 11: BRISC MRI 4-class CNN versus HOG + SVM comparison."""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch_directml

CLASSES = ['glioma', 'meningioma', 'pituitary', 'no_tumor']
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def classify_path(path):
    parts = [p.lower().replace('-', '_').replace(' ', '_') for p in path.parts[:-1]]
    for p in reversed(parts):
        if 'glioma' in p: return 0
        if 'meningioma' in p: return 1
        if 'pituitary' in p: return 2
        if any(k in p for k in ('notumor', 'no_tumor', 'non_tumor', 'normal', 'healthy')): return 3
    return None


def split_tag(path):
    for p in path.parts[:-1]:
        v = p.lower()
        if v in ('train', 'training'): return 'train'
        if v in ('test', 'testing'): return 'test'
        if v in ('val', 'valid', 'validation'): return 'val'
    return None


def discover(root):
    rows = []
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower() in EXTS:
            label = classify_path(p)
            if label is not None:
                rows.append({'path': str(p.resolve()), 'label': label, 'source_split': split_tag(p)})
    if not rows: raise RuntimeError('No labeled images found. Check the extracted dataset folders and class names.')
    return pd.DataFrame(rows)


def prepare_splits(df, seed):
    official = df.source_split.eq('train').any() and df.source_split.eq('test').any()
    if official:
        train = df[df.source_split == 'train'].copy()
        test = df[df.source_split == 'test'].copy()
        val = df[df.source_split == 'val'].copy()
        if val.empty:
            train, val = train_test_split(train, test_size=.15, random_state=seed, stratify=train.label)
    else:
        # Ignore existing val-only tags if official train/test folders are absent.
        trainval, test = train_test_split(df, test_size=.2, random_state=seed, stratify=df.label)
        train, val = train_test_split(trainval, test_size=.1875, random_state=seed, stratify=trainval.label)
    for name, frame in [('train',train),('val',val),('test',test)]:
        if frame.empty: raise RuntimeError(f'{name} split is empty')
    # Prevent same file path from crossing partitions.
    paths = [set(x.path) for x in (train, val, test)]
    if any(paths[i] & paths[j] for i,j in ((0,1),(0,2),(1,2))):
        raise RuntimeError('Overlapping image paths between splits')
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), official


def read_gray(path, size):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None: raise RuntimeError(f'Unreadable image: {path}')
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


def hog_features(frame, size):
    """Extract classical HOG descriptors using OpenCV (no scikit-image needed).

    16x16 cells, 2x2-cell blocks, 9 orientation bins, L2-Hys normalization.
    """
    cell = (16, 16)
    block = (32, 32)
    stride = (16, 16)
    descriptor = cv2.HOGDescriptor((size, size), block, stride, cell, 9)
    feats = []
    for p in frame.path:
        im = read_gray(p, size)
        feats.append(descriptor.compute(im).reshape(-1))
    return np.asarray(feats, dtype=np.float32)


class MRIDataset(Dataset):
    def __init__(self, frame, size, augment=False):
        self.frame, self.size, self.augment = frame, size, augment
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx):
        r = self.frame.iloc[idx]
        im = read_gray(r.path, self.size).astype(np.float32)/255.0
        if self.augment and random.random() < .5:
            im = np.fliplr(im).copy()
        return torch.from_numpy(im[None].copy()), int(r.label)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        inp = 1
        for out in (32,64,128,256):
            layers += [nn.Conv2d(inp,out,3,padding=1),nn.BatchNorm2d(out),nn.ReLU(inplace=True),
                       nn.Conv2d(out,out,3,padding=1),nn.BatchNorm2d(out),nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            inp = out
        self.features = nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(),nn.Dropout(.3),nn.Linear(256,4))
    def forward(self,x): return self.classifier(self.features(x))


def predict_cnn(model, loader, device):
    model.eval(); probs=[]; ys=[]
    with torch.no_grad():
        for x,y in loader:
            p = torch.softmax(model(x.to(device)),dim=1).cpu().numpy()
            probs.append(p); ys.extend(y.numpy().tolist())
    return np.asarray(ys), np.concatenate(probs)


def train_cnn(train, val, size, epochs, batch, lr, device, out, workers):
    train_loader = DataLoader(MRIDataset(train,size,True),batch_size=batch,shuffle=True,num_workers=workers)
    val_loader = DataLoader(MRIDataset(val,size),batch_size=batch,num_workers=workers)
    model = CNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best = -1.; wait = 0; history=[]
    start = time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train(); running=0.; n=0
        for x,y in train_loader:
            x,y=x.to(device),y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y)
            loss.backward(); optimizer.step()
            running+=loss.item()*len(y); n+=len(y)
        vy,vp=predict_cnn(model,val_loader,device)
        acc=accuracy_score(vy,vp.argmax(axis=1))
        history.append({'epoch':epoch,'train_loss':running/n,'val_accuracy':acc})
        print(f'CNN epoch {epoch}/{epochs}: loss={running/n:.4f}, val_accuracy={acc:.4f}',flush=True)
        if acc > best + 1e-5:
            best = acc
            wait = 0

            # Save model weights as CPU tensors for portability
            cpu_weights = {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
            }

            torch.save(cpu_weights, out / 'cnn.pt')

        else:
            wait += 1
            if wait >= 15 and epoch >= 25:
                print('Early stopping') 
                break           
    pd.DataFrame(history).to_csv(out/'cnn_history.csv',index=False)
    checkpoint = torch.load(
        out / 'cnn.pt',
        map_location='cpu',
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    return model,time.perf_counter()-start


def train_svm(train,val,size,out,seed):
    print('Extracting HOG features...',flush=True)
    t0=time.perf_counter()
    x=hog_features(train,size); xv=hog_features(val,size)
    # Hyperparameter selection uses validation only; test remains untouched.
    best=None; best_score=-1
    for c in (.1,1.,10.):
        for gamma in ('scale', .001):
            pipe=Pipeline([('scale',StandardScaler()),('svm',SVC(C=c,kernel='rbf',gamma=gamma,probability=True,random_state=seed))])
            pipe.fit(x,train.label.to_numpy())
            score=accuracy_score(val.label,pipe.predict(xv))
            print(f'SVM C={c}, gamma={gamma}: validation accuracy={score:.4f}',flush=True)
            if score>best_score: best_score=score;best=pipe
    joblib.dump(best,out/'hog_svm.joblib')
    return best,time.perf_counter()-t0


def evaluate(name, y, probs, train_time, model_path, out, inference_time, test_paths):
    pred=probs.argmax(axis=1)
    precision,recall,f1,_=precision_recall_fscore_support(y,pred,average='macro',zero_division=0)
    try: auc=roc_auc_score(y,probs,multi_class='ovr',average='macro',labels=np.arange(4))
    except ValueError: auc=float('nan')
    metrics={'model':name,'accuracy':accuracy_score(y,pred),'precision_macro':precision,
             'recall_macro':recall,'f1_macro':f1,'roc_auc_ovr_macro':auc,
             'training_seconds':train_time,'inference_ms_per_image':inference_time*1000/len(y),
             'model_size_mb':model_path.stat().st_size/(1024**2)}
    print('\n'+name+'\n'+classification_report(y,pred,labels=np.arange(4),target_names=CLASSES,zero_division=0))
    pd.DataFrame(classification_report(y,pred,labels=np.arange(4),target_names=CLASSES,zero_division=0,output_dict=True)).T.to_csv(out/f'{name}_classification_report.csv')
    cm=confusion_matrix(y,pred,labels=np.arange(4))
    plt.figure(figsize=(7,6));sns.heatmap(cm,annot=True,fmt='d',xticklabels=CLASSES,yticklabels=CLASSES,cmap='Blues')
    plt.xlabel('Predicted');plt.ylabel('Actual');plt.title(name+' confusion matrix');plt.tight_layout()
    plt.savefig(out/f'{name}_confusion_matrix.png',dpi=160);plt.close()
    plt.figure(figsize=(7,6))
    for k,label in enumerate(CLASSES):
        binary=(np.asarray(y)==k).astype(int)
        if len(np.unique(binary))<2: continue
        fpr,tpr,_=roc_curve(binary,probs[:,k]);plt.plot(fpr,tpr,label=label)
    plt.plot([0,1],[0,1],'k--',alpha=.4);plt.xlabel('False positive rate');plt.ylabel('True positive rate')
    plt.title(name+' one-vs-rest ROC');plt.legend();plt.tight_layout()
    plt.savefig(out/f'{name}_roc.png',dpi=160);plt.close()
    pd.DataFrame({'path':test_paths,'actual':np.asarray(y),'predicted':pred,
                  **{f'prob_{label}':probs[:,k] for k,label in enumerate(CLASSES)}}).to_csv(out/f'{name}_predictions.csv',index=False)
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('outputs'))
    parser.add_argument('--size',type=int,default=128)
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--inspect',action='store_true')
    args=parser.parse_args()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(args.seed)
    if args.size<32 or args.size%16:parser.error('--size must be >=32 and divisible by 16')
    df=discover(args.data)
    print('Discovered images by class:\n',df.label.map(lambda x:CLASSES[x]).value_counts().to_string())
    train,val,test,official=prepare_splits(df,args.seed)
    print(f'Official train/test split: {official}; train={len(train)}, val={len(val)}, test={len(test)}')
    if args.inspect:return
    args.out.mkdir(parents=True,exist_ok=True)
    manifest=pd.concat([frame.assign(split=tag) for tag,frame in [('train',train),('val',val),('test',test)]])
    manifest.to_csv(args.out/'split_manifest.csv',index=False)
    (args.out / 'config.json').write_text(
    json.dumps(
        {
            **vars(args),
            'data': str(args.data),
            'out': str(args.out),
            'official_split': bool(official)
        },
        indent=2
    )
    )      
    device=torch_directml.device()
    print('Device:',device,flush=True)
    cnn_path = args.out / 'cnn.pt'
    svm_path = args.out / 'hog_svm.joblib'
    if cnn_path.exists() and svm_path.exists():
        print('Loading trained models...')
        cnn = CNN().to(device)
        checkpoint = torch.load(cnn_path, map_location = 'cpu', weights_only = True)
        cnn.load_state_dict(checkpoint)
        cnn.eval()
        svm = joblib.load(svm_path)
        print('CNN and HOG + SVM models loaded.')
        cnn_time = 0.0
        svm_time = 0.0
    else:
        cnn,cnn_time=train_cnn(train,val,args.size,args.epochs,args.batch_size,args.lr,device,args.out,args.workers)
        svm,svm_time=train_svm(train,val,args.size,args.out,args.seed)
    # Time prediction on the same test partition, excluding image loading for SVM feature extraction
    test_loader=DataLoader(MRIDataset(test,args.size),batch_size=args.batch_size,num_workers=args.workers)
    if device.type=='cuda':torch.cuda.synchronize()
    t=time.perf_counter();y,cp=predict_cnn(cnn,test_loader,device)
    if device.type=='cuda':torch.cuda.synchronize()
    cnn_infer=time.perf_counter()-t
    t=time.perf_counter();x_test=hog_features(test,args.size);sp=svm.predict_proba(x_test)
    svm_infer=time.perf_counter()-t
    # sklearn SVC class order is sorted and matches the integer encoding here.
    if not np.array_equal(svm.classes_,np.arange(4)):
        raise RuntimeError('SVM class order unexpected')
    if not np.array_equal(y,test.label.to_numpy()):raise RuntimeError('Test labels out of order')
    # Avoid hidden state on Path: pass paths through an explicit argument instead.
    results=[]
    for name,probs,train_time,path,elapsed in [('cnn',cp,cnn_time,args.out/'cnn.pt',cnn_infer),
                                                ('hog_svm',sp,svm_time,args.out/'hog_svm.joblib',svm_infer)]:
        results.append(evaluate(name,y,probs,train_time,path,args.out,elapsed,test.path.tolist()))
    summary=pd.DataFrame(results);summary.to_csv(args.out/'comparison.csv',index=False)
    summary.set_index('model')[['accuracy','precision_macro','recall_macro','f1_macro','roc_auc_ovr_macro']].T.plot(kind='bar',figsize=(10,5),rot=20)
    plt.ylim(0,1);plt.tight_layout();plt.savefig(args.out/'comparison.png',dpi=160);plt.close()
    print('\nComparison:\n'+summary.to_string(index=False));print('\nSaved to',args.out.resolve())


if __name__=='__main__':main()
