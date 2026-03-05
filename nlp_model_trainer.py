import pandas as pd
import numpy as np
import pickle
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import warnings
import sys

warnings.filterwarnings('ignore')

# Download required NLTK data (run once)
import nltk
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')


class ComplaintClassifier:
    def __init__(self):
        self.model = None
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """Advanced text preprocessing"""
        if pd.isna(text):
            return ""
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)   # remove special characters
        text = ' '.join(text.split())   # remove extra whitespace
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in self.stop_words and len(word) > 2]
        return ' '.join(words)
    
    def load_and_prepare_data(self, filepath):
        """Load and prepare the dataset"""
        print("Loading dataset...")
        try:
            df = pd.read_csv(filepath)
            # Standardize column names to 'description' and 'department'
            df.columns = ['description', 'department']
        except FileNotFoundError:
            print(f"❌ CRITICAL ERROR: The dataset file '{filepath}' was not found.")
            return None
        except Exception as e:
            print(f"❌ CRITICAL ERROR: Could not read the CSV file. Error: {e}")
            return None


        print(f"Dataset loaded with {len(df)} samples")
        print("Preprocessing text...")
        df['processed_description'] = df['description'].apply(self.preprocess_text)
        df = df.dropna(subset=['processed_description'])
        df = df[df['processed_description'].str.len() > 0]
        return df
    
    def hyperparameter_tuning(self, X_train, y_train):
        """Finds the best model and parameters using GridSearchCV."""
        print("\nPerforming hyperparameter tuning for Logistic Regression...")
        pipeline = Pipeline([
            ('vectorizer', TfidfVectorizer(stop_words='english', min_df=2, max_df=0.95)),
            ('classifier', LogisticRegression(random_state=42, max_iter=2000, solver='liblinear'))
        ])
        param_grid = {
            'vectorizer__max_features': [5000, 10000, None],
            'vectorizer__ngram_range': [(1, 1), (1, 2)],
            'classifier__C': [0.1, 1, 10],
            'classifier__penalty': ['l1', 'l2']
        }
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=5,
            scoring='accuracy', n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)
        print(f"Best parameters found: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        return grid_search.best_estimator_
    
    def evaluate_model(self, model, X_test, y_test, department_names):
        """Evaluates the final model and saves a confusion matrix."""
        print("\nEvaluating final model performance...")
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Final Test Accuracy: {accuracy:.4f}")
        print("\nFinal Classification Report:")
        # Ensure all department names are included in the report
        print(classification_report(y_test, y_pred, labels=department_names, zero_division=0))
        
        cm = confusion_matrix(y_test, y_pred, labels=department_names)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                      xticklabels=department_names, yticklabels=department_names)
        plt.title('Confusion Matrix for Best Model')
        plt.ylabel('Actual Department')
        plt.xlabel('Predicted Department')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        print("✅ Confusion matrix saved to 'confusion_matrix.png'")
        
    def save_model_and_map(self, model, df, model_filename, map_filename):
        """Saves the trained model and the department map."""
        print(f"\nSaving model as {model_filename}...")
        joblib.dump(model, model_filename)
        print("✅ Model saved successfully!")

        # Create and save the department map needed by the main app
        department_labels = sorted(list(df['department'].unique()))
        
        # This map will be populated with IDs by the main app upon startup
        departments_map_for_app = {label: None for label in department_labels}
        
        with open(map_filename, 'wb') as f:
            pickle.dump(departments_map_for_app, f)
        print(f"✅ Department map saved to {map_filename}")


def main():
    """Main function to run the training pipeline."""
    classifier = ComplaintClassifier()
    dataset_path = 'municipal_complaint_dataset_cleaned.csv'
    
    df = classifier.load_and_prepare_data(dataset_path)
    if df is None:
        return False
        
    X = df['processed_description']
    y = df['department']
    
    # Stratified split to maintain class distribution, important for imbalanced datasets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Find the best model through hyperparameter tuning
    best_model = classifier.hyperparameter_tuning(X_train, y_train)
    
    # Evaluate the best model on the test set
    department_names = sorted(df['department'].unique())
    classifier.evaluate_model(best_model, X_test, y_test, department_names)
    
    # Save the final model and map for the Flask app to use
    classifier.save_model_and_map(best_model, df, 
                                  'complaint_classifier.pkl', 
                                  'departments_map.pkl')
    return True


if __name__ == "__main__":
    print("\n--- Starting Advanced NLP Model Training Pipeline ---")
    training_successful = main()
    
    if not training_successful:
        print("\n❌ SCRIPT FAILED. Please review the errors above.")
        sys.exit(1)
    else:
        print("\n✅ SCRIPT COMPLETED SUCCESSFULLY. Model files are ready for the application.")

