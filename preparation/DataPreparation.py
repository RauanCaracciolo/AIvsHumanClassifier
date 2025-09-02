import pandas as pd
import scipy.sparse as sp
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
#Read the Dataset.
AI_human_df = pd.read_csv('../data/AI_Human.csv')
#Function to clear the text.
def clear_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]","", text)
    return text
#Gets a sample of 20% of the Dataset, because my pc is literally crashing trying to compute 1GB of Data.
AI_human_sample = AI_human_df.sample(frac=0.2)
#Apply the clear text in each row.
AI_human_sample['text'] = AI_human_sample['text'].apply(clear_text)

#Get the features and label.
x = AI_human_sample['text']
y = AI_human_sample['generated']
#Separates the dataset in test and train.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

#Vectorize the text data.
vec = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
x_train_vec = vec.fit_transform(x_train)
x_test_vec = vec.fit_transform(x_test)

#Saves the X in separate file.
sp.save_npz('../data/AI_Human_train_x.npz', x_train_vec)
sp.save_npz('../data/AI_Human_test_x.npz', x_test_vec)
#Saves the Y in separate file.
pd.DataFrame(y_train).to_csv('../data/AI_Human_train_y.csv', index=False)
pd.DataFrame(y_test).to_csv('../data/AI_Human_test_y.csv', index=False)
