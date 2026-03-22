import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

diabetes_health_indicators_data = pd.read_csv("diabetes_012_health_indicators_BRFSS2015.csv")

feature_matrix = diabetes_health_indicators_data.drop('Diabetes_012', axis=1)
feature_label = diabetes_health_indicators_data['Diabetes_012']

features_train, features_test, labels_train, labels_test = train_test_split(
    feature_matrix, feature_label, test_size=0.2, random_state=42)

diabete_prediction_model = DecisionTreeClassifier(criterion='entropy', class_weight='balanced', max_depth = 5)
diabete_prediction_model.fit(features_train, labels_train)

predicted_diabetes = diabete_prediction_model.predict(features_test)

# Test and Training Accuracy
test_accuracy = accuracy_score(labels_test, predicted_diabetes)
print(f'Test Accuracy: {test_accuracy}')

train_accuracy = accuracy_score(labels_train, diabete_prediction_model.predict(features_train))
print(f'Training Accuracy: {train_accuracy}')

print(classification_report(labels_test, predicted_diabetes))

predicted_diabetes_probability = diabete_prediction_model.predict_proba(features_test)

print(f"ROC AUC: {roc_auc_score(labels_test, predicted_diabetes_probability, multi_class='ovr')}")

# Check for missing values
# print("Missing Values:")
# print(diabetes_health_indicators_data.isnull().sum())

# Check for duplicates
# print("\nDuplicates:")
# print(diabetes_health_indicators_data.duplicated().sum())

# Check data types
# print("\nData Types:")
# print(diabetes_health_indicators_data.dtypes)
#
# print(diabetes_health_indicators_data.shape)