#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  2 12:42:11 2025


"""


import numpy as np
import pandas as pd

from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, average_precision_score, confusion_matrix) 

from utils import consts as ue

def compute_models_metrics(y_true, y_pred, model_name, train_exec_time=None,
                           test_exec_time=None, train_memory=None, test_memory=None,
                           y_proba_1 = None, y_proba_0 = None, average='macro'):
    
    if y_proba_1 is not None and y_proba_0 is not None:
       try:
           roc_auc = [roc_auc_score(y_true, y_proba_0), roc_auc_score(y_true, y_proba_1)]
       except ValueError:
           roc_auc = None
       try:
           pr_auc = [average_precision_score(y_true, y_proba_0), average_precision_score(y_true, y_proba_1)]
       except ValueError:
           pr_auc = None
    else:
       roc_auc = None
       pr_auc = None
       
    #Save : All the metrics in a csv file + model name + dataset name
    metrics_summary = {
        "train_exec_time": train_exec_time,
        "test_exec_time": test_exec_time,
        "train_memory": train_memory,
        "test_memory": test_memory,
        
        "Confusion Matrix": confusion_matrix(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
        "PR AUC ": roc_auc,
        "ROC AUC": pr_auc,
        "Precison": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average=average, zero_division=0)
    }
    return metrics_summary




def compute_complexity(xai_model_name, explanation_values, X_test, model_preds, ml_model, mode="Feature_Importance", threshold=1e-5):
    if xai_model_name == ue._MODEL_SHAP:
        
        if ml_model == ue._MODEL_RandomForest:

            complexity = np.mean([
                np.count_nonzero(np.abs(explanation_values[i][:,0]) > threshold)
                for i in range(len(X_test))
            ])
        elif ml_model == ue._MODEL_XGBClassifier:

            complexity = np.mean([
                np.count_nonzero(np.abs(explanation_values[i]) > threshold)
                for i in range(len(X_test))
            ])
            
        elif ml_model == ue._MODEL_SVClassifier:
                complexity = np.mean([
                np.count_nonzero(np.abs(explanation_values[i][:,0]) > threshold)
                for i in range(len(X_test))
            ])


    elif xai_model_name == ue._MODEL_LIME:
        #ToDo Do it as for Shap using the threshold
        #ToDo Count only the non zero values
        complexity = np.mean([
            np.count_nonzero(np.array([abs(weight) for _, weight in exp.as_list()]) > threshold)
            for exp in explanation_values
        ])    

         
             
    elif xai_model_name == ue._MODEL_ANCHORS:
        #ToDo Do it as for Shap using the threshold
        complexities = []
        for exp in explanation_values:
            complexities.append(len(exp.anchor))
         #   print("exp.anchor")
         #   print(exp.anchor)
        complexity = np.mean(complexities)
       # print("complexities")
       # print(complexities)
        
    return complexity

def compute_fidelity(explainer,model_preds, X_test, ml_model, shap_array, top_k=5, max_depth_of_dt=3):
    '''
    Parameters
    ----------
    explainer : TYPE
        DESCRIPTION.
    model_preds : TYPE
        DESCRIPTION.
    X_test : TYPE
        DESCRIPTION.
    shap_array : TYPE
        DESCRIPTION.
    top_k : TYPE, optional
        DESCRIPTION. The default is 5.
    max_depth_of_dt : TYPE, optional
        DESCRIPTION. The default is 3.

    Returns
    -------
    None.

    '''
    from sklearn.tree import DecisionTreeClassifier

    # Fidelity: build a surrogate model on top-k important SHAP features
    X_np = X_test.to_numpy() if hasattr(X_test, "to_numpy") else X_test

    top_k_indices = np.argsort(-np.abs(shap_array), axis=1)[:, :top_k]

    X_test_reduced = np.zeros_like(X_np)
    for i in range(X_np.shape[0]):
        idxs = top_k_indices[i].flatten()
        X_test_reduced[i, idxs] = X_np[i, idxs]

    surrogate = DecisionTreeClassifier(max_depth=max_depth_of_dt)
    surrogate.fit(X_test_reduced, model_preds)

    fidelity = accuracy_score(model_preds, surrogate.predict(X_test_reduced))

    return fidelity


def compute_fidelity_lime(X_to_explain, explainer_results, model,model_preds, ml_model, num_instances=50, threshold=0.5, num_samples=500):

    
    fidelities = []
    #for i in range(min(num_instances, len(explainer_results))):
    for i in range(len(explainer_results)):
        exp = explainer_results[i]
        x_instance = X_to_explain.iloc[i].values
        
        # Génère le voisinage local autour de l'instance
        X_local = np.random.normal(loc=x_instance, scale=0.1, size=(num_samples, X_to_explain.shape[1]))
        
        # Prédictions de la boîte noire
        y_black_box = model.predict(X_local)

        # Détecte la classe prédite pour cibler la bonne explication
        #Because lime gives an explanation for each of the classe for all the observations.
        #So better to detect the predicted class to choose the good explanation to test
        pred_class = np.argmax(model.predict_proba([x_instance])[0])
        
        # Récupère les poids et l'intercept de la surrogate locale
        feature_indices = [idx for idx, _ in exp.local_exp[pred_class]]
        feature_weights = np.array([w for _, w in exp.local_exp[pred_class]])
        intercept = exp.intercept[pred_class]

        # Calcule la prédiction de la surrogate
        X_selected = X_local[:, feature_indices]
        y_lime_surrogate = np.dot(X_selected, feature_weights) + intercept
        y_lime_surrogate = (y_lime_surrogate > threshold).astype(int)

        # Calcule la fidelity
        fidelity = accuracy_score(y_black_box, y_lime_surrogate)
        fidelities.append(fidelity)
        
    
    return np.mean(fidelities), fidelities

"""
def compute_fidelity_anchor(X_to_explain, explainer_results, model, num_instances=50, threshold=0.5, num_samples=500):
   
    fidelities = []
    #for i in range(min(num_instances, len(explainer_results))):
    for i in range(len(explainer_results)):
        exp = explainer_results[i]
        print("exp.precision")
        print(exp.precision)
        fidelity = exp.precision
        fidelities.append(fidelity)
    
    return np.mean(fidelities), fidelities
"""

def compute_fidelity_anchor(X_to_explain, explainer_results, model,model_preds, ml_model, num_instances=50, threshold=0.5, num_samples=500):

   
    fidelities = []
    
    for exp in explainer_results[:num_instances]:
         if isinstance(exp.precision, (list, np.ndarray)):
             fidelity = np.mean(exp.precision)
         elif isinstance(exp.precision, dict):
             fidelity = np.mean(list(exp.precision.values()))
         else:
            fidelity = exp.precision
         fidelities.append(fidelity)
        #fidelity = exp.precision
        #fidelities.append(fidelity)
    return np.mean(fidelities), fidelities