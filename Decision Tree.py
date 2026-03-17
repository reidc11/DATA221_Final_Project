import pandas as pd

diabetes_health_indicators_data = pd.read_csv("diabetes_012_health_indicators_BRFSS2015.csv")

feature_matrix = diabetes_health_indicators_data.drop('Diabetes_012', axis=1)
feature_label = diabetes_health_indicators_data['Diabetes_012']