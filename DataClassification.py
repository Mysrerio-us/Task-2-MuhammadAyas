import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.inspection import permutation_importance

def run_diagnostic_pipeline(filepath):
    try:
        # data loading...
        df = pd.read_csv(filepath)
        df = df.dropna(axis=1, how='all')
        X = df.drop(columns=['id', 'diagnosis']).select_dtypes(include=[np.number])
        y = df['diagnosis'].map({'M': 1, 'B': 0}).values
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        #optimization - find and visualize optimal K...
        k_range = np.arange(1, 21)
        train_scores = []
        test_scores = []
        
        for k in k_range:
            knn = Pipeline([('imputer', SimpleImputer()), ('scaler', StandardScaler()), ('knn', KNeighborsClassifier(n_neighbors=k))])
            knn.fit(X_train, y_train)
            train_scores.append(knn.score(X_train, y_train))
            test_scores.append(knn.score(X_test, y_test))

        #visualization - Elbow Method for K...
        plt.figure(figsize=(8, 4))
        plt.plot(k_range, train_scores, label='Train Accuracy')
        plt.plot(k_range, test_scores, label='Test Accuracy')
        plt.xlabel('Number of Neighbors (K)')
        plt.ylabel('Accuracy')
        plt.title('Optimal K Selection')
        plt.legend()
        plt.show()

        #best pipeline model...
        best_k = k_range[np.argmax(test_scores)]
        print(f"Optimal K selected: {best_k}")
        
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=best_k))
        ])
        pipeline.fit(X_train, y_train)
        
        #feature omportance Visualization...
        perm_importance = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=42)
        sorted_idx = perm_importance.importances_mean.argsort()[-10:] # Top 10 features
        
        plt.figure(figsize=(10, 6))
        plt.barh(X.columns[sorted_idx], perm_importance.importances_mean[sorted_idx])
        plt.title("Top 10 Feature Importance")
        plt.show()

        #matrix & Curve...
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        #confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm, display_labels=['Benign', 'Malignant']).plot(cmap='Blues')
        plt.title("Confusion Matrix")
        plt.show()

        #ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f'AUC = {auc(fpr, tpr):.2f}')
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve (Diagnostic Precision)')
        plt.legend()
        plt.show()

        print("\nFinal Classification Report:\n", classification_report(y_test, y_pred))

    except Exception as e:
        print(f"Pipeline Error: {e}")

if __name__ == "__main__":
    run_diagnostic_pipeline("data.csv")