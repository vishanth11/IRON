"""Consistent binary stress-test metrics."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

def binary_robustness_metrics(y, pred, clean=None) -> dict:
    y=np.asarray(y,dtype=int);pred=np.asarray(pred,dtype=int)
    if y.ndim!=1 or y.shape!=pred.shape or not len(y) or set(np.unique(y))- {0,1} or set(np.unique(pred))- {0,1}: raise ValueError("Aligned binary labels required")
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); acc=accuracy_score(y,pred); bal=balanced_accuracy_score(y,pred); mf=f1_score(y,pred,average="macro",zero_division=0)
    out={"accuracy":float(acc),"balanced_accuracy":float(bal),"macro_f1":float(mf),"precision":float(precision_score(y,pred,zero_division=0)),"recall":float(recall_score(y,pred,zero_division=0)),"negative_recall":float(tn/(tn+fp)) if tn+fp else None,"positive_recall":float(tp/(tp+fn)) if tp+fn else None,"false_positive_rate":float(fp/(fp+tn)) if fp+tn else None,"false_negative_rate":float(fn/(fn+tp)) if fn+tp else None,"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
    if clean is not None: out["macro_f1_degradation_clean_minus_perturbed"]=float(clean["macro_f1"]-mf);out["balanced_accuracy_degradation_clean_minus_perturbed"]=float(clean["balanced_accuracy"]-bal)
    return out
