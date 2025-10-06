import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

data = {
    'document': [
        'I love playing football',
        'The new smartphone is amazing',
        'Football match tonight',
        'Latest technology trends',
        'smartphone reviews',
        'Football fans cheering',
    ],
    'category':[0, 1, 0, 1, 1, 0]  # 0: Sports category, 1: Technology category
}

df = pd.DataFrame(data)

print(df)

X = df['document']
y = df['category']

#counVectorizer tokenizes the text (splits into words) and creates binary vector
# representing the present (1) or absence (0) of each word.
vectorizer = CountVectorizer(binary=True) #Ensures that we get aone-hot encoding style matrix
X_vectorized = vectorizer.fit_transform(X)

print(X_vectorized.toarray())


# Split the dataset into training and test sets
x_train, x_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)

# Initialize the Naive Bayes classifier
clf = MultinomialNB()

# Train the classifier with the training data
clf.fit(x_train, y_train)

# Make predictions on the test set
y_pred = clf.predict(x_test)

# Calculate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy of the model:", accuracy)

# create two new documents and classify them either as Sports or Technology
sample_documents = [
    'Football fever grips the nation',
    'Exciting new smartphone launch event'
]

#convert the same documents into bineary feature vectors
sample_X_documents = vectorizer.transform(sample_documents)

print(sample_X_documents.toarray())

#Use the trained model to predict the categories of the new documents
predictions = clf.predict(sample_X_documents)

print("Predictions for sample documents", predictions)