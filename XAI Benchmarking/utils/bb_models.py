
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun  2 12:37:55 2025

@author: mtogbe
"""

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from sklearn.svm import SVC

import time

from utils.functions import functions
func = functions("Test.ipynb")

from utils.utilities_functions import utilities_functions
u_func = utilities_functions()

def execute_xgboost(X_train, X_test, y_train, y_test, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42):

    # Initialize and train XGBoost model
    model = xgb.XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, 
                              max_depth=max_depth, random_state=random_state)
    
    # Reset column names
    X_train.columns = range(X_train.shape[1])
    X_test.columns = range(X_test.shape[1])
    
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    train_exec_time = end_time - start_time
    
    # Make predictions with XGBoost
    start_time = time.time()
    preds = model.predict(X_test)
    end_time = time.time()
    test_exec_time = end_time - start_time
    
    #print(preds)
    test_with_results = func.concat_3_columns(X_test, y_test, preds)
    
    y_proba_1 = model.predict_proba(X_test)[:, 1]
    y_proba_0 = model.predict_proba(X_test)[:, 0]
    
    return train_exec_time, test_exec_time, test_with_results, model, y_proba_1, y_proba_0

def execute_RF(X_train, X_test, y_train, y_test):
    
    
    
    # Initialize and train RF model
    model = RandomForestClassifier()
    
    # Reset column names
    X_train.columns = range(X_train.shape[1])
    X_test.columns = range(X_test.shape[1])
    
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    train_exec_time = end_time - start_time
    
    # Make predictions with RF
    start_time = time.time()
    preds = model.predict(X_test)
    end_time = time.time()
    test_exec_time = end_time - start_time
    
    #print(preds)
    test_with_results = func.concat_3_columns(X_test, y_test, preds)
    
    y_proba_1 = model.predict_proba(X_test)[:, 1]
    y_proba_0 = model.predict_proba(X_test)[:, 0]
    
    return train_exec_time, test_exec_time, test_with_results, model, y_proba_1, y_proba_0


def execute_SVC(X_train, X_test, y_train, y_test, kernel='rbf', probability=True):
    
    
    
    # Initialize and train RF model
    model = SVC(kernel=kernel, probability=probability)
    
    # Reset column names
    X_train.columns = range(X_train.shape[1])
    X_test.columns = range(X_test.shape[1])
    
    start_time = time.time()
    model.fit(X_train, y_train)
    end_time = time.time()
    train_exec_time = end_time - start_time
    
    # Make predictions with SVC
    start_time = time.time()
    preds = model.predict(X_test)
    end_time = time.time()
    test_exec_time = end_time - start_time
    
    #print(preds)
    test_with_results = func.concat_3_columns(X_test, y_test, preds)
    
    y_proba_1 = model.predict_proba(X_test)[:, 1]
    y_proba_0 = model.predict_proba(X_test)[:, 0]
    
    return train_exec_time, test_exec_time, test_with_results, model, y_proba_1, y_proba_0

