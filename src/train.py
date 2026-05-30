import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv('data/gender_dataset.csv')

model = Pipeline([
 ('vectorizer', CountVectorizer(analyzer='char',ngram_range=(2,3))),
 ('classifier', MultinomialNB())
])

model.fit(df['name'], df['gender'])

import os
os.makedirs('models', exist_ok=True)

with open('models/gender_model.pkl','wb') as f:
    pickle.dump(model, f)

print('Model saved successfully')
