#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  2 12:40:50 2025

"""

import time

import shap
from lime.lime_tabular import LimeTabularExplainer
from alibi.explainers import AnchorTabular
#from anchor import anchor_tabular
#from anchor.anchor_tabular import AnchorTabularExplainer #Last commit is 3 years ago (https://github.com/marcotcr/anchor)

from utils import metrics
from utils import consts as ue


def execute_shap(model, X_for_background, X_to_explain, model_preds, ml_model, threshold=1e-5, link="logit"):
    if ml_model == ue._MODEL_SVClassifier:
        background = shap.sample(X_for_background, 100)
        #background = X_for_background[:100]


#def execute_lime(model, X_for_background, X_to_explain, model_preds, ml_model, num_features=10, num_samples = 500, threshold_complexity=1e-5, threshold_fidelity=0.5):

        explainer = shap.KernelExplainer(model.predict_proba, background, link=link)
        start_time = time.time()
        shap_values = explainer(X_to_explain)
        exec_time = time.time() - start_time
    
    else:
        #X = np.array(X)
        explainer = shap.Explainer(model, X_for_background)  # model is your trained black-box
       
        start_time = time.time()
        shap_values = explainer(X_to_explain, check_additivity=False)
        #shap_values = explainer(X_to_explain)
        exec_time = time.time() - start_time
   
    complexity = metrics.compute_complexity(mode="Feature_Importance", xai_model_name=ue._MODEL_SHAP, explanation_values=shap_values.values, X_test=X_to_explain, model_preds=model_preds, ml_model=ml_model, threshold=threshold)
    
    fidelity = metrics.compute_fidelity(explainer=explainer, model_preds = model_preds, ml_model=ml_model, X_test=X_to_explain, top_k=5, shap_array=shap_values.values, max_depth_of_dt=3)
    
    return exec_time, fidelity, complexity, shap_values, explainer 

def execute_lime(model, X_for_background, X_to_explain, model_preds, ml_model, num_features=10, num_samples = 500, threshold_complexity=1e-5, threshold_fidelity=1.0):
    
    # Initialize LIME Explainer
    explainer = LimeTabularExplainer(
        training_data=X_for_background.values,
        feature_names=X_for_background.columns.tolist(),
        class_names=["Class 0", "Class 1"],
        discretize_continuous=True, 
        mode='classification'
        
    )
    #print("num_features = "+str(num_features))
    explainer_results = []
    explanations = []
    exec_time = 0
    for i in range(len(X_to_explain)):
        
        
        start_exec = time.time()
        exp = explainer.explain_instance(data_row=X_to_explain.values[i], predict_fn=model.predict_proba, 
                                         num_features=num_features, num_samples=num_samples,
                                         labels=[0,1])
        
        exec_time += (time.time() - start_exec)
        
        explainer_results.append(exp)
        explanations.append(exp.local_exp)
    
    complexity = metrics.compute_complexity(mode="Feature_Importance", xai_model_name=ue._MODEL_LIME, explanation_values=explainer_results, X_test=X_to_explain, model_preds=model_preds, ml_model=ml_model, threshold=threshold_complexity)

    #complexity = metrics.compute_complexity(mode="Feature_Importance", xai_model_name=ue._MODEL_LIME, explanation_values=explainer_results, X_test=X_to_explain, threshold=threshold_complexity, model_preds=model_preds, ml_model=ml_model)
    
    fidelity, fidelities = metrics.compute_fidelity_lime(X_to_explain=X_to_explain, explainer_results=explainer_results, model=model, model_preds=model_preds, ml_model=ml_model, num_instances=50, threshold=threshold_fidelity, num_samples=num_samples)
    
    return exec_time, fidelity, complexity, explanations, explainer 


def execute_anchor(model, X_for_background, X_to_explain, model_preds, ml_model, num_features = 10, num_samples = 500, threshold_precision=0.95, threshold_complexity=1e-5, threshold_fidelity=0.5):

#def execute_anchor(model, X_for_background, X_to_explain, model_preds, num_features = 10, num_samples = 500, threshold_precision=0.95, threshold_complexity=1e-5, threshold_fidelity=0.5):

    explainer = AnchorTabular(
        #predict_fn = model_preds, 
        predictor = model.predict, 
        feature_names = X_for_background.columns.tolist(),
        )

    explainer.fit(X_for_background.values)


    explainer_results = []
    #explanations = []
   # complexities = []
    exec_time = 0

    for i in range (len(X_to_explain)):
        instance = X_to_explain.values[i]
        
        start_time = time.time()
        exp = explainer.explain(instance, threshold = threshold_precision, coverage_samples=num_samples, delta = 0.1, tau = 0.15, batch_size = 100)
        exec_time += time.time() - start_time


        explainer_results.append(exp)
        

        complexity = metrics.compute_complexity(mode="Feature_Importance", xai_model_name=ue._MODEL_ANCHORS, 

                                                explanation_values=explainer_results, X_test=X_to_explain, model_preds=model_preds, ml_model=ml_model, 
                                                threshold=threshold_complexity)
        
        fidelity, fidelities = metrics.compute_fidelity_anchor(X_to_explain=X_to_explain, explainer_results=explainer_results, model=model, model_preds=model_preds, ml_model=ml_model, num_instances=50, threshold=threshold_fidelity, num_samples=num_samples)

       


    return exec_time, fidelity, complexity, explainer_results, explainer