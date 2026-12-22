import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import warnings
warnings.filterwarnings('ignore')

if __name__ == '__main__':
    
    file_path = '../Python/PythonProject/Nhóm/pendigits_txt.csv'
    df = pd.read_csv(file_path, header=None)

    print("--- First 5 Rows of the Dataset ---")
    print(df.head())

    print("\n--- Dataset Summary Info ---")
    print(df.info())

    print("\n--- Check for missing value ---")
    print(df.isnull().sum())

    print("\n--- Check dataset type ---")
    print(df.dtypes)

    target_column = df.columns[-1] # Assuming the last column is the target class
    print(f"Using '{target_column}' as the target class column.")

    #Exploring the dataset through visualization
    sns.countplot(x=df.iloc[:, -1])
    plt.title('Class Distribution')
    plt.show()

    for col in df.columns[:-1]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    numeric_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numeric_df.corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        correlation_matrix, 
        annot=True, 
        fmt='.2f', 
        cmap='coolwarm', 
        annot_kws={"size": 8})
    plt.title('Correlation Heatmap')
    plt.show()

    #Exploring the dataset through Random Forest Classifier
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    param_dist = {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }

    rf_base = RandomForestClassifier(random_state=42)

    rf_random = RandomizedSearchCV(
        estimator=rf_base, 
        param_distributions=param_dist, 
        n_iter=15, 
        cv=5, 
        random_state=42, 
        n_jobs=-1,  # Uses all available CPU cores for speed
        verbose=1   # Prints out tracking progress in the terminal
    )

    # Fit the random search model
    rf_random.fit(X_train, y_train)

    print("\nBest Parameters Found:")
    print(rf_random.best_params_)

    # Use the optimized model configuration for evaluations
    best_rf_classifier = rf_random.best_estimator_
    y_pred = best_rf_classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
confusion_matrix = confusion_matrix(y_test, y_pred)
classification_report = classification_report(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy:.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix)
print("\nClassification Report:")
print(classification_report)

plt.figure(figsize=(10, 7))
sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
