import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

diabetes_health_indicators_data = pd.read_csv("diabetes_012_health_indicators_BRFSS2015.csv")

feature_matrix = diabetes_health_indicators_data.drop('Diabetes_012', axis=1)
feature_label = diabetes_health_indicators_data['Diabetes_012']

features_train, features_test, labels_train, labels_test = train_test_split(
    feature_matrix, feature_label, test_size=0.2, random_state=42)

diabete_prediction_model = DecisionTreeClassifier(criterion = 'entropy')
diabete_prediction_model.fit(features_train, labels_train)

predicted_diabetes = diabete_prediction_model.predict(features_test)