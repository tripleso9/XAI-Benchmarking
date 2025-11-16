#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 20 16:56:14 2025

@author: mtogbe
"""

import numpy as np
import pandas as pd

from utils.functions import functions
func = functions("Test.ipynb")

from utils.utilities_functions import utilities_functions
u_func = utilities_functions()

from utils import bb_models
from utils import xai_models

from utils import consts as ue

from utils import metrics as models_metrics

class experimentations():
    
    all_metrics_summary = pd.DataFrame()
    
    def __init__(self, whoCalledMe):
        self.__setattr__("whoCalledMe", whoCalledMe)
        self.all_metrics_summary = pd.DataFrame()
    
    """
        Execute specific 
        datasets : Table of Table of dataframes = X, y, X_train, X_test, y_train, y_test
                    Example : [[xtrain, xtest, ytrain, ytest], [xtrain, xtest, ytrain, ytest]]
        models : Table of differents ML models names to execute
                    Example : ["XGBClassifier", "RandomForest", "Model2", ....]
        xai : Table of differents XAI models names to execute
                    Example : ["SHAP", "ANCHORS", "LIME", ....]
        kwargs : dictionnary of parameters
    """
    def execute_comparison(self, models, datasets, dataset_names, xai, metrics, 
                           percentage_of_dataset_to_explain:[] = [1],
                           number_of_execution=10, **kwargs):
        
        #all_metrics_summary = pd.DataFrame()
        for data_num in range(0,len(datasets)):
            dataset_name = dataset_names[data_num]
            print()
            print("**************************** Working on Dataset "+dataset_name+" ****************************")
            dataset = datasets[data_num]
            _, _, X_train, X_test, y_train, y_test = dataset[0], dataset[1], dataset[2], dataset[3], dataset[4], dataset[5]
            
            if "num_features" in kwargs:
                num_features = int(len(X_test.columns) * kwargs.get("num_features", 1))
                print(f'len(X_test): {len(X_test):.4f}')
                print(f'num_features: {num_features:.4f}')
                
            if "num_samples" in kwargs:
                num_samples = int(len(X_train) * kwargs.get("num_samples", 1))
                print(f'len(X_train): {len(X_train):.4f}')
                print(f'num_samples: {num_samples:.4f}')
            
            for ml_model in models:
                
                if ml_model == ue._MODEL_XGBClassifier:
            
                    #print(kwargs)
                    #print("kwargs.get(max_depth, 3) = "+str(kwargs.get("max_depth", 3)))
                    train_exec_time, test_exec_time, test_with_results, model, y_proba_1, y_proba_0 = bb_models.execute_xgboost(X_train, X_test, y_train, y_test, 
                                                                             n_estimators=kwargs.get("n_estimators", 100), 
                                                                             learning_rate=kwargs.get("learning_rate", 0.1), 
                                                                             max_depth=kwargs.get("max_depth", 3), 
                                                                             random_state=kwargs.get("random_state", 42))
                elif ml_model == ue._MODEL_RandomForest:
            
                    train_exec_time, test_exec_time, test_with_results, model, y_proba_1, y_proba_0 = bb_models.execute_RF(X_train, X_test, y_train, y_test)
                
                
                elif ml_model == ue._MODEL_SVClassifier:
                    train_exec_time, test_exec_time, test_with_results, model, y_proba_1, y_proba_0 =bb_models.execute_SVC(X_train, X_test, y_train, y_test, kernel='rbf', probability=True)
                    
               
                    
                metrics = models_metrics.compute_models_metrics(y_true=y_test, y_pred=test_with_results["ModelPrediction"], 
                                                                model_name=ml_model, train_exec_time=train_exec_time, 
                                                                test_exec_time=test_exec_time, y_proba_1 = y_proba_1,
                                                                y_proba_0 = y_proba_0)
                

                print("----- Black box model and its used parameters "+str(ml_model)+" ---------------------")
                
                
                self.save_metrics(dataset_name = dataset_name, dataset_size = len(X_test), 
                                  xai_method = None, xai_parameters = None,
                                 xai_exec_time = 0.0, xai_fidelity = 0.0, 
                                 xai_complexity = 0.0, 
                                 bb_model_name = ml_model, bb_model_parameters = model, bb_metrics = metrics,
                                 execution_number = "BB model testing")
                
                for xai_model in xai:
                    print("------ XAI Model running "+ str(xai_model)+" ---------------------")
                    for explain_size in percentage_of_dataset_to_explain:
                        X_to_explain = test_with_results.sample(n=None, frac=explain_size, replace=False, 
                                                                 weights=None, random_state=None, axis=None, 
                                                                 ignore_index=False)
                        print("--------- Explain size "+ str(explain_size)+" ---------------------")
                        #print(samples_all)
                        sample_preds = X_to_explain["ModelPrediction"]
                        X_to_explain.drop(columns = ["TrueLable"], inplace=True)
                        X_to_explain.drop(columns = ["ModelPrediction"], inplace=True)
                        if len(X_to_explain) != len(sample_preds):
                            print(f" len(X_to_explain) = {len(X_to_explain) :f} while len(sample_preds) = {len(sample_preds) :f}")
                            raise ValueError("len(X_to_explain) != len(sample_preds).")
                            #return
                        
                        
                        
                        exec_time_tab, fidelity_tab, complexity_tab = [], [], []
                        for i in range(0, number_of_execution):
                            print("--------------- Execution N° "+ str(i)+" ---------------------")
                            if xai_model == ue._MODEL_SHAP:
                                exec_time, fidelity, complexity, shap_values, explainer = xai_models.execute_shap(
                                    model = model, X_for_background = X_train, X_to_explain = X_to_explain, model_preds = sample_preds, ml_model = ml_model) 
                                # This transformation is mandatory because SHAP gives an explication for each class in the case of RF
                                feature_names = X_to_explain.columns.tolist()
                                if ml_model == ue._MODEL_RandomForest:
                                    df_shap_values_values = self.shap_to_long_df(shap_values.values, feature_names)
                                elif ml_model == ue._MODEL_XGBClassifier:
                                    df_shap_values_values = pd.DataFrame(data=shap_values.values, columns=feature_names, index=range(0, len(X_to_explain)))
                                elif ml_model == ue._MODEL_SVClassifier:
                                    #df_shap_values_values = self.shap_to_long_df(shap_values feature_names)
                                    df_shap_values_values = self.shap_to_long_df(shap_values.values, feature_names)
                                
                                df_shap_values_values.describe()    
                                file_name = u_func.save_results_data(data_name=dataset_name, method_name=ml_model, 
                                                      execution_object=xai_model, data=None, names=None, 
                                                      alldataset=df_shap_values_values, 
                                                      folder_path=ue._ANALYSIS_RESULTS_FOLDER_PATH,
                                                      type_result = "shap_values.values", exec_number = i)                      
                                '''
                                u_func.save_results_data(data_name=dataset_name, method_name=ml_model, 
                                                      execution_object=xai_model, data=None, names=None, 
                                                      alldataset=pd.DataFrame(shap_values.data), 
                                                      folder_path=ue._ANALYSIS_RESULTS_FOLDER_PATH,
                                                      type_result = "shap_values.data", exec_number = i)                      
                                u_func.save_results_data(data_name=dataset_name, method_name=ml_model, 
                                                      execution_object=xai_model, data=None, names=None, 
                                                      alldataset=pd.DataFrame(shap_values.base_values), 
                                                      folder_path=ue._ANALYSIS_RESULTS_FOLDER_PATH,
                                                      type_result = "shap_values.base_values", exec_number = i)
                                '''
                            elif xai_model == ue._MODEL_LIME:
                                
                                #print("kwargs.get(num_features, 10) = "+str(kwargs.get("num_features", 10)))
                                exec_time, fidelity, complexity, explanations, explainer = xai_models.execute_lime(

                                    model = model, X_for_background = X_train, X_to_explain = X_to_explain, model_preds = sample_preds, ml_model = ml_model, 

                                    num_features=num_features, 
                                    num_samples=num_samples, 
                                    threshold_complexity=kwargs.get("threshold_complexity", 1e-5), 
                                    threshold_fidelity=kwargs.get("threshold_fidelity", 0.5)
                                                                  )
                                    
                                file_name = u_func.save_results_data(data_name=dataset_name, method_name=ml_model, 
                                                      execution_object=xai_model, data=None, names=None, 
                                                      alldataset=pd.DataFrame(explanations), 
                                                      folder_path=ue._ANALYSIS_RESULTS_FOLDER_PATH,
                                                      type_result = "explanation.local_exp", exec_number = i) 
                                
                            elif xai_model == ue._MODEL_ANCHORS:
                                
                                #print("kwargs.get(num_features, 10) = "+str(kwargs.get("num_features", 10)))
                                exec_time, fidelity, complexity, explanations, explainer = xai_models.execute_anchor(
#<<<<<<< Updated upstream
                                    model = model, X_for_background = X_train, X_to_explain = X_to_explain, ml_model = ml_model, model_preds = sample_preds,
                                    num_features=num_features, 
#=======
#                                    model = model, X_for_background = X_train, X_to_explain = X_to_explain, model_preds = sample_preds,
#                                    num_features=num_features, ml_model=ml_model,
#>>>>>>> Stashed changes
                                    num_samples=num_samples, 
                                    threshold_precision=kwargs.get("threshold_precision", 0.95),
                                    threshold_complexity=kwargs.get("threshold_complexity", 1e-5), 
                                    threshold_fidelity=kwargs.get("threshold_fidelity", 0.5)
                                                                  )
                                
                                file_name = u_func.save_results_data(data_name=dataset_name, method_name=ml_model, 
                                                      execution_object=xai_model, data=None, names=None, 
                                                      alldataset=pd.DataFrame(explanations), 
                                                      folder_path=ue._ANALYSIS_RESULTS_FOLDER_PATH,
                                                      type_result = "explanation.anchor", exec_number = i) 
                            #Save : the shap_array, shap_valuesin a csv file with the name of the XAI + the number of execution + name of dataset
                                
                            
                                
                            exec_time_tab.append(exec_time) 
                            fidelity_tab.append(fidelity) 
                            complexity_tab.append(complexity)
                            
                            self.save_metrics(dataset_name = dataset_name, dataset_size = len(X_to_explain), 
                                              xai_method = xai_model, xai_parameters = explainer,
                                             xai_exec_time = exec_time, xai_fidelity = fidelity, 
                                             xai_complexity = complexity, 
                                             bb_model_name = ml_model, bb_model_parameters = model, bb_metrics = None,
                                             execution_number = i, results_file_name=file_name)
                            # Save SHAP explanation arrays
                    
                            # Save full SHAP values (as .values might be part of SHAP object)
                        
                        self.save_metrics(dataset_name = dataset_name, dataset_size = len(X_to_explain), 
                                          xai_method = xai_model, xai_parameters = explainer,
                                         xai_exec_time = np.mean(exec_time_tab), xai_fidelity = np.mean(fidelity_tab), 
                                         xai_complexity = np.mean(complexity_tab), 
                                         bb_model_name = ml_model, bb_model_parameters = model, bb_metrics = None,
                                         execution_number = "Average of above",results_file_name="")
                        
        # Save metrics summary                
        print("All the results are here : "+u_func.save_results_data(data_name="Experiments", method_name="models", 
                              execution_object="xai_models", data=None, names=None, 
                              alldataset=self.all_metrics_summary, 
                              folder_path=ue._ANALYSIS_RESULTS_FOLDER_PATH,
                              type_result = "Experiments results", exec_number = "All"))
    
        
        #ToDO : Compute the average of the table of everything
        #Save : All the metrics in a csv file
        return self.all_metrics_summary
    
    
    
    def save_metrics(self, dataset_name = None, dataset_size = None, xai_method = None, xai_parameters = None,
                     xai_exec_time = None, xai_fidelity = None, xai_complexity = None, 
                     bb_model_name = None, bb_model_parameters = None, bb_metrics = None,
                     execution_number = None, results_file_name = None):
        metrics_summary = {
            "Dataset": dataset_name,
            "Testset_size": dataset_size,
            "Model_name": bb_model_name,
            "Model_parameters": bb_model_parameters,
            "Model_performances": bb_metrics,
            
            "XAI_method": xai_method,
            "XAI_parameters ": xai_parameters,
            "Number_of_execution": execution_number,
            "Execution_time": xai_exec_time,
            "Fidelity": xai_fidelity,
            "Complexity": xai_complexity,
            "Result_file_path": results_file_name
        }
        self.all_metrics_summary = pd.concat([self.all_metrics_summary, pd.DataFrame([metrics_summary])], ignore_index=True)
        
    def show_plot(self, shap, shap_values, X):
        shap.summary_plot(shap_values, X)
    
        
    def shap_to_long_df(self, shap_values, feature_names=None):
        """
        Transforme un array SHAP (n_samples, n_features, n_classes)
        en DataFrame de forme (n_samples * n_classes, n_features)
        avec colonnes 'sample' et 'class'.
    
        Parameters:
        - shap_values : numpy array, shape=(n_samples, n_features, n_classes)
        - feature_names : list de str, noms des features (optionnel)
    
        Returns:
        - df : pd.DataFrame avec colonnes ['sample', 'class', features...]
        """
        n_samples, n_features, n_classes = shap_values.shape
    
        # Transpose pour avoir (classes, samples, features)
        reshaped = shap_values.transpose(2, 0, 1).reshape(-1, n_features)
    
        # Création DataFrame
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        df = pd.DataFrame(reshaped, columns=feature_names)
    
        # Ajout colonnes sample et class
        #df["sample"] = np.repeat(np.arange(n_samples), n_classes)
        #df["class"] = np.tile(np.arange(n_classes), n_samples)
        """
            Change because the result wasn't good. It was not suitable for the result of the transpose and reshape
            update 01/07/2025 MT
        """
        # Ajout colonnes sample et class
        samples = np.arange(n_samples)
        df["sample"] = np.append(samples, samples)
       
        classes = np.tile(0, n_samples)
        df["class"] = np.append(classes, np.tile(1, n_samples))
    
        # Réorganiser colonnes : sample, class, features...
        cols = ["sample", "class"] + feature_names
        df = df[cols]
    
        return df
    