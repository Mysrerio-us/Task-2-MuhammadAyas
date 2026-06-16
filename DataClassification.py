import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def run_diagnostic_pipeline(filepath):
    try:
        # load data
        df = pd.read_csv(filepath)
        
        x = df.drop(columns=['id', 'diagnosis']).select_dtypes(include=[np.number]).values
        y = df['diagnosis'].values
        
        #structural integrity - split
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        
        # Creating a Pipeline: Impute -> Scale -> KNN
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier())
        ])
        
        # 4. tuning to find optimal K
        k_range = range(1, 31)
        k_scores = []
        for k in k_range:
            pipeline.set_params(knn__n_neighbors=k)
            scores = cross_val_score(pipeline, x_train, y_train, cv=5, scoring='accuracy')
            k_scores.append(scores.mean()*100)
        
        best_k = k_range[np.argmax(k_scores)]
        print(f"Optimal K selected: {best_k} (Accuracy: {max(k_scores):.4f}%)")
        
        # Visualize K-Tuning
        plt.figure(figsize=(8, 4))
        plt.plot(k_range, k_scores, marker='o', linestyle='dashed', color='purple')
        plt.title('Elbow Method: Accuracy vs K')
        plt.xlabel('Value of K')
        plt.ylabel('Cross-Validated Accuracy')
        plt.grid(True)
        plt.show()
        
        # 5. Final Model Execution
        pipeline.set_params(knn__n_neighbors=best_k)
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        
        # 6. Output Validation
        cm = confusion_matrix(y_test, predictions)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Malignant'])
        disp.plot(cmap='Blues')
        plt.title(f"Confusion Matrix (K={best_k})")
        plt.show()
        
    except FileNotFoundError:
        print("Error: 'data.csv' not found. Please check the file path.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    run_diagnostic_pipeline("data.csv")