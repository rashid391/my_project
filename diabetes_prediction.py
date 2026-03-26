import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def load_dataset():
    """Load the diabetes dataset from sklearn"""
    from sklearn.datasets import load_diabetes
    
    # Load the diabetes dataset
    diabetes = load_diabetes()
    
    # Create DataFrame
    df = pd.DataFrame(data=diabetes.data, columns=diabetes.feature_names)
    df['target'] = diabetes.target
    
    # Convert target to binary classification (1 if diabetes progression > median, else 0)
    median_target = np.median(diabetes.target)
    df['target'] = (df['target'] > median_target).astype(int)
    
    print("Dataset Shape:", df.shape)
    print("\nFeatures:", diabetes.feature_names)
    print("\nTarget Distribution:")
    print(df['target'].value_counts())
    
    return df

def preprocess_data(df):
    """Preprocess the data"""
    # Check for missing values
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    return X, y

def train_model(X_train, y_train):
    """Train the Random Forest model"""
    # Initialize the model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Train the model
    rf_model.fit(X_train, y_train)
    
    return rf_model

def evaluate_model(model, X_test, y_test):
    """Evaluate the model and print metrics"""
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return accuracy

def feature_importance(model, feature_names):
    """Plot feature importance"""
    importance = model.feature_importances_
    
    # Create DataFrame for visualization
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Plot feature importance
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance_df, x='importance', y='feature')
    plt.title('Feature Importance')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\nFeature Importance:")
    print(feature_importance_df)

def main():
    """Main function to run the diabetes prediction pipeline"""
    print("=== Diabetes Prediction Machine Learning Project ===\n")
    
    # Load dataset
    print("Loading dataset...")
    df = load_dataset()
    
    # Preprocess data
    print("\nPreprocessing data...")
    X, y = preprocess_data(df)
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set size: {X_train.shape[0]}")
    print(f"Testing set size: {X_test.shape[0]}")
    
    # Scale features
    print("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    print("Training Random Forest model...")
    model = train_model(X_train_scaled, y_train)
    
    # Evaluate model
    print("Evaluating model...")
    accuracy = evaluate_model(model, X_test_scaled, y_test)
    
    # Show feature importance
    print("\nAnalyzing feature importance...")
    feature_importance(model, X.columns)
    
    print(f"\n=== Project Complete ===")
    print(f"Final Model Accuracy: {accuracy:.4f}")
    print(f"Confusion matrix saved as 'confusion_matrix.png'")
    print(f"Feature importance plot saved as 'feature_importance.png'")

if __name__ == "__main__":
    main()
