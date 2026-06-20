import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import numpy as np

# Constants
TEST_SIZE = 0.2
RANDOM_STATE = 42


# Load and preprocess data
def load_and_preprocess_data(file_path):
    """
    Load data from a CSV file and preprocess it by handling missing values and outliers.

    Parameters:
    file_path (str): Path to the CSV file.

    Returns:
    pd.DataFrame: Preprocessed data.
    """
    try:
        data = pd.read_csv(file_path)
        data.fillna(data.mean(), inplace=True)
        data = data[(data['time'] >= 0) & (data['time'] <= 24)]
        return data
    except FileNotFoundError:
        print("File not found. Please check the file path.")
        return None
    except pd.errors.EmptyDataError:
        print("No data in file. Please check the file contents.")
        return None


# Split data into training and testing sets
def split_data(data):
    """
    Split data into training and testing sets.

    Parameters:
    data (pd.DataFrame): Preprocessed data.

    Returns:
    tuple: Training features, testing features, training target, testing target.
    """
    features = data[['time', 'day_of_week']]
    target = data['occupancy']
    X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=TEST_SIZE,
                                                        random_state=RANDOM_STATE)
    return X_train, X_test, y_train, y_test


# Create a pipeline with scaling and Random Forest Classifier
def create_pipeline():
    """
    Create a pipeline with scaling and Random Forest Classifier.

    Returns:
    Pipeline: Pipeline with scaling and Random Forest Classifier.
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier())
    ])
    return pipeline


# Train model with hyperparameter tuning
def train_model(X_train, y_train):
    """
    Train a model with hyperparameter tuning.

    Parameters:
    X_train (pd.DataFrame): Training features.
    y_train (pd.Series): Training target.

    Returns:
    Pipeline: Trained model with optimal hyperparameters.
    """
    pipeline = create_pipeline()
    param_grid = {
        'clf__n_estimators': [10, 50, 100, 200],
        'clf__max_depth': [None, 5, 10, 15]
    }
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1_macro')
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_


# Evaluate model
def evaluate_model(model, X_test, y_test):
    """
    Evaluate the performance of the model.

    Parameters:
    model (Pipeline): Trained model.
    X_test (pd.DataFrame): Testing features.
    y_test (pd.Series): Testing target.

    Returns:
    tuple: Accuracy, precision, recall, F1 score.
    """
    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    return accuracy, precision, recall, f1


# Make prediction
def make_prediction(model, sample):
    """
    Make a prediction using the trained model.

    Parameters:
    model (Pipeline): Trained model.
    sample (pd.DataFrame): Sample data.

    Returns:
    tuple: Prediction, probability.
    """
    prediction = model.predict(sample)
    probability = model.predict_proba(sample)[0][1]
    return prediction, probability


# Main function
def main():
    file_path = 'parking_data.csv'
    data = load_and_preprocess_data(file_path)
    if data is not None:
        X_train, X_test, y_train, y_test = split_data(data)
        model = train_model(X_train, y_train)
        accuracy, precision, recall, f1 = evaluate_model(model, X_test, y_test)
        print('Accuracy:', accuracy)
        print('Precision:', precision)
        print('Recall:', recall)
        print('F1 score:', f1)
        sample = pd.DataFrame([[10, 0]], columns=['time', 'day_of_week'])
        prediction, probability = make_prediction(model, sample)
        print('Prediction (1=occupied, 0=free):', prediction[0])
        print('Probability of finding space:', round(1 - probability, 2))


if __name__ == "__main__":
    main()
