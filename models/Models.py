import scipy.sparse as sp
import pandas as pd
from Evaluator import TextModelEvaluator, evaluate_models
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

#Load the previous treated data.
x_train = sp.load_npz("../data/AI_Human_train_x.npz")
x_test = sp.load_npz("../data/AI_Human_test_x.npz")

y_train = pd.read_csv("../data/AI_Human_train_y.csv")["generated"].values
y_test = pd.read_csv("../data/AI_Human_test_y.csv")["generated"].values

#Creates a new evaluator class, here you can change the test_size, randon_state and stratify values.
evaluator = TextModelEvaluator(x_train, x_test, y_train, y_test)
#Some models to test.
models = {
    "LogReg": LogisticRegression(max_iter=1000),
    "LinearSVC": LinearSVC(),
    "MultinomialNB": MultinomialNB()
}

print(evaluate_models(evaluator, models, plot=True))