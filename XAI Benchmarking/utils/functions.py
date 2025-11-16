
# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import pandas as pd
#import sys
#sys.path.append('../')
from sklearn.model_selection import train_test_split
from IPython.display import display
import seaborn as sns
import matplotlib.pyplot as plt

class functions():
    
    datasets_folder = "../datasets/"
    
    def __init__(self, whoCalledMe):
        self.__setattr__("whoCalledMe", whoCalledMe)
    
    
    def describe_dataset(self, X, display_all = False, show_colums_name = False, 
                         info_about_columns = False, describe_dataset = False, 
                         value_count = False, correlation = False, 
                         boxplot = False):
        if display_all:
            pd.set_option('display.max_rows', None)
            print("\n *************************************************************")
        if show_colums_name:
            print("List of the columns")
            print(X.columns)
            print("\n *************************************************************")
        if info_about_columns:
            print("Info about columns")
            #print(X.info())
            display(X.info())
            print("\n *************************************************************")
        if describe_dataset:
            print("Description of the dataset")
            #print(X.describe(include="all"))
            display(X.describe(include="all"))
        if value_count :
            print("\n *************************************************************")
            print("Value count for each column")
            for i in X.columns:
                #print(X[i].value_counts())
                display(X[i].value_counts())
                print()
        
        if correlation :
            print("\n *************************************************************")
            print("Correlation matrix")
            display(X.corr())
            print("\n *************************************************************")
            print("Correlation matrix heatmap")
            # create a new figure
            fig2, ax2 = plt.subplots(1)
            # compute the matrix correlation
            corr = X.corr()
            # draw the correlation matrix
            sns.heatmap(corr)
            # show the figures
            fig2.show()
            
        if boxplot :
            print("\n *************************************************************")
            print("Box plot")
            # create a figure
            fig1, ax1 = plt.subplots(1)
            # draw the box plots
            sns.boxplot(data=X, orient="v")
            ax1.set_xticklabels(ax1.get_xticklabels(), rotation=90)
    
    def read_csv_with_statistics(self, file_path_without_extension, use_exactly_my_given_path = True, file_extension =".csv", delimiter=';', header="infer", columns_name = None, 
                                 display_all = False, show_colums_name = False, info_about_columns = False, describe_dataset = False, 
                                 value_count = False, correlation = False, boxplot = False):
        if not use_exactly_my_given_path:
            file_path = self.datasets_folder+file_path_without_extension+file_extension
        else:
            file_path = file_path_without_extension+file_extension
            
        df = pd.read_csv(file_path, delimiter=delimiter, skipinitialspace=True, header=header)
        if columns_name != None:
            df.columns = columns_name
        self.describe_dataset(X=df,display_all = display_all, show_colums_name = show_colums_name, 
                                info_about_columns = info_about_columns, describe_dataset = describe_dataset, 
                                value_count = value_count, correlation = correlation, 
                                boxplot = boxplot)
        
        return df
    
    
    def split_dataset(self, X, y, test_percentage=0.2, train_percentage=0.8, random_state = 42):
        X_train, X_test, y_train, y_test = train_test_split(X,y ,train_size = train_percentage, random_state =random_state)
        return  X_train, X_test, y_train, y_test
    
    def split_dataset_x_y(self, X, ycolumn_name):
        y = X[ycolumn_name]
        x = X.drop(ycolumn_name, axis=1)
        return x, y
    
    def split_datasets_train_test(self, x, y, test_percentage, shuffle=False, should_stratitfy=False, random_state = None):
        if(should_stratitfy):
            xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=test_percentage, stratify=y, shuffle=shuffle, random_state = random_state)
        else:
            xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=test_percentage, random_state = random_state)
        return  xtrain, xtest, ytrain, ytest
    
    def split_wholedataset_train_test(self, X, ycolumn_name, test_percentage, shuffle=False, should_stratitfy=False, random_state = None):
        x, y = self.split_dataset_x_y(X, ycolumn_name)
        xtrain, xtest, ytrain, ytest = self.split_datasets_train_test(x, y, test_percentage, shuffle=shuffle, should_stratitfy=should_stratitfy)
        return  x, y, xtrain, xtest, ytrain, ytest
    
    def save_results_in_file():
        """df_pred = pd.DataFrame(X_test)
        df_pred["TrueLable"] = y_test.values if hasattr(y_test, "values") else y_test
        df_pred["ModelPrediction"] = model_preds
        df_pred.to_csv(f"{model_name}_{dataset_name}_predictions.csv", index=False)"""
        
    """
        To concat dataframes
    """
    def concat_3_columns(self, X, y, ypred):
        pdX = pd.DataFrame(X)
        pdy = pd.DataFrame(y)
        pdypred = pd.DataFrame(ypred)
        
        pdX["TrueLable"] = pdy
        pdX.reset_index(drop=True, inplace=True)
        pdX["ModelPrediction"] = pdypred
        #pdX = pd.concat([pdX, pdy, pdypred], axis=0, ignore_index=True, sort=False)
        return pdX
