# Heart Failure Prediction with Tree Models

A guided project where I predict heart disease from patient data and compare three models: a decision tree, a random forest and XGBoost.

The goal was to learn how these models work and how their hyperparameters affect overfitting.
It follows the *Tree Ensembles* material of the Machine Learning Specialization (DeepLearning.AI / Stanford Online).

## Dataset

[Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) on Kaggle, by fedesoriano.
It has 918 patients and 11 features (age, sex, chest pain type, blood pressure, cholesterol, ECG results, max heart rate and others).
The target is `HeartDisease` (1 or 0).

The data is not in this repo. Download `heart.csv` and put it in a `data/` folder.

## What I did

- One-hot encoded the 5 categorical columns (11 features became 20 columns)
- Split the data 80/20 into train and validation
- Tuned the decision tree with `max_depth` and `min_samples_split`, and used train vs validation accuracy to see overfitting
- Did the same for the random forest, with `n_estimators` added
- Trained XGBoost with early stopping on part of the training set
- Compared the three final models

Final hyperparameters:
- Decision tree: `max_depth=4`, `min_samples_split=50`
- Random forest: `n_estimators=100`, `max_depth=16`, `min_samples_split=10`
- XGBoost: `learning_rate=0.1`, up to 500 trees with early stopping after 10 rounds

## Results

The comparison table and chart are at the end of the notebook.
The random forest and XGBoost reach a similar validation accuracy, and both beat the single decision tree.

## Run it

```
pip install -r requirements.txt
jupyter notebook heart_failure_tree_ensembles.ipynb
```

## Limitations

- I chose the hyperparameters with the validation set, so its score is a bit optimistic. There is no separate test set.
- I tuned one hyperparameter at a time, without cross-validation.
- `Cholesterol` has many zeros that are probably missing values. I kept them as they are.
- I only measured accuracy. Recall, precision and ROC-AUC are not measured.
