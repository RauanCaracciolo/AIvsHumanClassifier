# AI vs Humans Classifiers
This project contains an ML solution for predicting if an text is written by a human or a AI.
## Tecnologies 🚀
* **Python:** Main proggraming language.
    ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
* **Scikit-learn:** Machine learning Library, used to process the data, train and evaluate the models.
    ![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
* **Pandas:** Data manipulation Library.
    ![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
* **Matplotlib:** Data visualization Library.
    ![Matplotlib](https://img.shields.io/badge/Matplotlib-315A9E?style=for-the-badge&logo=matplotlib&logoColor=white)

## The process 💻

### Data preparation.
In this project, we use the public dataset found in (https://www.kaggle.com/datasets/shanegerami/ai-vs-human-text).

First, we need to treat the data to utilize in a machine learning model.
1. This dataset is almost 600k rows, and my computer is a bit weaker to face this big dataset, so i just take an 20% of the dataset as sample.
2. Now, with the sample, we will clear the text and padronize it.
3. Separates the X(Feature) and Y(Label).
4. Separates the x and y in train and test.
5. Now we vectorize the text data to be used by the models.
6. And save for future use.
 
### Evaluating and comparing models
In this project, i put a little more efort to create two classes to evaluate the binary classification models, one returns a text evaluation and the other a visual evaluation with pyplot, feel free to utilize this generic classes, in the next projects i made with this type of classification i will use them too.

<img width="1366" height="657" alt="Oloco" src="https://github.com/user-attachments/assets/5a92f267-f32b-4255-871f-1a471ca25f46" />


