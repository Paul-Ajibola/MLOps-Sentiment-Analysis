import numpy as np
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer

# fetch the data from data/processed
train_data = pd.read_csv('./data/processed/train_processed.csv')
test_data = pd.read_csv('./data/processed/test_processed.csv')

# Handle any missing values left over from preprocessing
train_data.fillna('', inplace=True)
test_data.fillna('', inplace=True)

# apply BoW
X_train = train_data['content'].values
y_train = train_data['sentiment'].values

X_test = test_data['content'].values
y_test = test_data['sentiment'].values

# Apply Bag of Words (CountVectorizer)
# Setting max_features to 50 keeps the model simple for your first run
vectorizer = CountVectorizer(max_features=50)

# Fit the vectorizer on the training data and transform it
X_train_bow = vectorizer.fit_transform(X_train)

# Transform the test data using the same vectorizer
X_test_bow = vectorizer.transform(X_test)

# Convert the sparse matrix to a DataFrame for easier viewing
train_df = pd.DataFrame(X_train_bow.toarray())

# Add the target labels back to the training and testing DataFrames
train_df['label'] = y_train

test_df = pd.DataFrame(X_test_bow.toarray())
test_df['label'] = y_test

# Create a storage directory for the engineered features
data_path = os.path.join("data", "features")

# Build the 'data/features' folder structure
os.makedirs(data_path, exist_ok=True)

# Save the final engineered datasets as CSVs
train_df.to_csv(os.path.join(data_path, "train_bow.csv"), index=False)
test_df.to_csv(os.path.join(data_path, "test_bow.csv"), index=False)