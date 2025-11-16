from LORESA.LoreSA.util import *
from LORESA.LoreSA.util_lore import *

from utils.functions import functions
func = functions("Test.ipynb")

import numpy as np

from sklearn.preprocessing import LabelEncoder


def prepare_wdbc_dataset(display_all = False, show_colums_name = False, info_about_columns = False, describe_dataset = True, 
                         value_count = False, correlation = False, boxplot = False, test_percentage=0.3, random_state = 42):
    print("************************wdbc************************************")
    column_name = ['ID', 'Diagnosis', 'radius1', 'texture1', 'perimeter1', 'area1', 'smoothness1', 'compactness1', 'concavity1', 'concave_points1', 'symmetry1', 'fractal_dimension1', 'radius2', 'texture2', 'perimeter2', 'area2', 'smoothness2', 'compactness2', 'concavity2', 'concave_points2', 'symmetry2', 'fractal_dimension2', 'radius3', 'texture3', 'perimeter3', 'area3', 'smoothness3', 'compactness3', 'concavity3', 'concave_points3', 'symmetry3', 'fractal_dimension3']
    df = func.read_csv_with_statistics("wdbc", delimiter=',', 
                                       file_extension =".data", 
                                       header=None, columns_name = column_name, use_exactly_my_given_path = False,
                                     display_all = display_all, show_colums_name = show_colums_name, info_about_columns = info_about_columns,
                                     describe_dataset = describe_dataset, 
                                     value_count = value_count, correlation = correlation, boxplot = boxplot)
    
    # Malignant (M) = 1, Benign (B) = 0
    #result.infer_objects(copy=False)
    df['Diagnosis'] = df['Diagnosis'].replace({'B':0, 'M':1})
    
    if describe_dataset:
        df.describe(include="all")
    
    return func.split_wholedataset_train_test(X=df, ycolumn_name = "Diagnosis", test_percentage = test_percentage, 
                                                                            shuffle=False, 
                                                                            should_stratitfy=False,
                                                                            random_state = random_state)

def prepare_diabetes2_dataset(display_all = False, show_colums_name = False, info_about_columns = False, describe_dataset = True, 
                         value_count = False, correlation = False, boxplot = False, test_percentage=0.3, random_state = 42):
    print("************************diabetes2************************************")
    df = func.read_csv_with_statistics("diabetes2", 
                                       delimiter=',', file_extension =".csv", header="infer", columns_name = None,  use_exactly_my_given_path = False,
                                     display_all = display_all, show_colums_name = show_colums_name, info_about_columns = info_about_columns,
                                     describe_dataset = describe_dataset, 
                                     value_count = value_count, correlation = correlation, boxplot = boxplot)
    
    df["SkinThickness"] = df["SkinThickness"].replace(0,df["SkinThickness"].mean())
    df["Insulin"] = df["Insulin"].replace(0,df["Insulin"].mean())
    
    if describe_dataset:
        df.describe(include="all")
    
    return func.split_wholedataset_train_test(X=df, ycolumn_name = "Outcome", test_percentage = test_percentage, 
                                                                            shuffle=False, 
                                                                            should_stratitfy=False,
                                                                            random_state = random_state)

def prepare_indian_liver_patient_dataset(display_all = False, show_colums_name = False, info_about_columns = False, describe_dataset = True, 
                         value_count = False, correlation = False, boxplot = False, test_percentage=0.3, random_state = 42):
    print("************************Indian_Liver_Patient************************************")
    df = func.read_csv_with_statistics("Indian Liver Patient", 
                                       delimiter=',', file_extension =".csv", header="infer", columns_name = None,  use_exactly_my_given_path = False,
                                     display_all = display_all, show_colums_name = show_colums_name, info_about_columns = info_about_columns,
                                     describe_dataset = describe_dataset, 
                                     value_count = value_count, correlation = correlation, boxplot = boxplot)
    
    df["alkphos"] = df["alkphos"].replace(np.nan,df["alkphos"].mean())
    #df.drop(['gender'], axis = 1, inplace = True, errors = 'ignore')
    df['gender'] = df['gender'].replace({'Female':0, 'Male':1})
    
    if describe_dataset:
        df.describe(include="all")
    
    return func.split_wholedataset_train_test(X=df, ycolumn_name = "is_patient", test_percentage = test_percentage, 
                                                                            shuffle=False, 
                                                                            should_stratitfy=False,
                                                                            random_state = random_state)


def prepare_heart_decease_dataset(display_all = False, show_colums_name = False, info_about_columns = False, describe_dataset = True, 
                         value_count = False, correlation = False, boxplot = False, test_percentage=0.3, random_state = 42):
    print("************************heart decease************************************")
    column_name = ['age', 'sex', 'chest pain', 'resting blood pressure', 'serum cholestoral', 'fasting blood sugar', 'resting electrocardiographic', 'maximum heart rate achieved',' exercise induced angina', 'oldpeak',' the slope of the peak exercise ST segment', 'number of major vessels', 'tha', 'label']
    df = func.read_csv_with_statistics("heart decease", 
                                       delimiter=' ', file_extension =".dat", header=None, columns_name = column_name,  use_exactly_my_given_path = False,
                                     display_all = display_all, show_colums_name = show_colums_name, info_about_columns = info_about_columns,
                                     describe_dataset = describe_dataset, 
                                     value_count = value_count, correlation = correlation, boxplot = boxplot)
    
    df = df.fillna(0)
    df["label"] = df["label"].replace(1, 0)
    df["label"] = df["label"].replace(2, 1)
    
    if describe_dataset:
        df.describe(include="all")
    
    return func.split_wholedataset_train_test(X=df, ycolumn_name = "label", test_percentage = test_percentage, 
                                                                            shuffle=False, 
                                                                            should_stratitfy=False,
                                                                            random_state = random_state)




def prepare_stroke_dataset(display_all = False, show_colums_name = False, info_about_columns = False, describe_dataset = True, 
                         value_count = False, correlation = False, boxplot = False, test_percentage=0.3, random_state = 42):
    print("************************stroke************************************")
    df = func.read_csv_with_statistics("stroke", delimiter=',', 
                                       file_extension =".csv", 
                                       header='infer', columns_name = None, use_exactly_my_given_path = False,
                                     display_all = display_all, show_colums_name = show_colums_name, info_about_columns = info_about_columns,
                                     describe_dataset = describe_dataset, 
                                     value_count = value_count, correlation = correlation, boxplot = boxplot)
    
    #result.infer_objects(copy=False)
    df.fillna(df.mean(numeric_only=True), inplace=True)
    
    categorical_cols = ['gender', 'ever_married', 'Residence_type', 'work_type', 'smoking_status']
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    df.drop('id', axis=1, inplace=True)
    
    if describe_dataset:
        df.describe(include="all")
    
    return func.split_wholedataset_train_test(X=df, ycolumn_name = "stroke", test_percentage = test_percentage, 
                                                                            shuffle=False, 
                                                                            should_stratitfy=False,
                                                                            random_state = random_state)