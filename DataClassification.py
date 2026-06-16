import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split

data = pd.read_csv("data.csv")

x = data.drop(columns=['id','diagnosis']).values
y = data['diagnosis'].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state = 2)

plt.scatter(x_train[y_train == 'B', 0], x_train[y_train == 'B', 1], color = 'tab:green', label = 'benign')
plt.scatter(x_train[y_train == 'M', 0], x_train[y_train == 'M', 1], color = 'tab:red', label = 'malignant')

plt.xlabel('Radius Mean')
plt.ylabel('Texture Mean')

plt.legend()
plt.show()



def euclidean_distance(a,b):
    return np.sqrt(np.sum( (a-b) ** 2))


class KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, x, y):
        self.x_train = x
        self.y_train = y
        
    def predict(self, new_points    ):
        predictions = [self.predict_class(new_point) for new_point in new_points]
        return np.array(predictions)


    def predict_class(self, new_point):
        distances = [euclidean_distance(point,new_point) for point in self.x_train]
        
        k_nearest_indecies = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_nearest_indecies]
        
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        
        return most_common


knn = KNN(5)
knn.fit(x_train,y_train)
predctions = knn.predict(x_test)
accuracy = np.mean(predctions == y_test) *100
print(f"Accuracy : {accuracy: .2f}%")