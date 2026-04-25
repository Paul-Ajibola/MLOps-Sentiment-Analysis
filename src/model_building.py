import numpy as np
import pandas as pd
import os
import pickle
from sklearn.ensemble import GradientBoostingClassifier

# fetch the data from data/features
train_data = pd.read_csv('./data/features/train_bow.csv')
test_data = pd.read_csv('./data/features/test_bow.csv')

# Split into features (X) and labels (y)
X_train = train_data.iloc[:, :-1].values
y_train = train_data.iloc[:, -1].values

X_test = test_data.iloc[:, :-1].values
y_test = test_data.iloc[:, -1].values

# define and train the model
# RandomForest is a great choice for robust classification
clf = GradientBoostingClassifier(n_estimators=50)
clf.fit(X_train, y_train)

# save the model
model_path = 'model.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(clf, f)