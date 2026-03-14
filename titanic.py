import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

train_df = pd.read_csv("train.csv")

# PassengerId  Survived  Pclass  Name  Sex  Age  SibSp  Parch  Ticket  Fare  Cabin  Embarked

target = "Survived"

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

X = train_df[features]

y = train_df[target]

print(X)
print(y)

X_train, X_validate, y_train, y_validate = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)

print(X_train)
print(y_train)
print(X_validate)
print(y_validate)

numerical_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

numerical_transformer = Pipeline(steps = [("imputer", SimpleImputer(strategy = "median")), ("scaler", StandardScaler())])
categorical_transformer = Pipeline(steps = [("imputer", SimpleImputer(strategy = "most_frequent")), ("onehot", OneHotEncoder(handle_unknown = "ignore"))])

preprocessor = ColumnTransformer(transformers = [("numerical", numerical_transformer, numerical_features), ("categorical", categorical_transformer, categorical_features)])

model = Pipeline(steps = [("preprocessor", preprocessor), ("classifier", LogisticRegression(max_iter = 1000))])
model.fit(X_train, y_train)
y_validate_predict = model.predict(X_validate)

print("Validation Accuracy: ", accuracy_score(y_validate, y_validate_predict))
print("\nConfusion Matrix: ")
print(confusion_matrix(y_validate, y_validate_predict))
print("\nClassification Report: ")
print(classification_report(y_validate, y_validate_predict))

models = {
    "Logistic": LogisticRegression(max_iter = 1000), 
    "DecisionTree": DecisionTreeClassifier(random_state = 42),
    "RandomForest": RandomForestClassifier(random_state = 42),
    "GradientBoosting": GradientBoostingClassifier(learning_rate = 0.068, random_state = 42)
}

for name, classifier in models.items():
    pipe = Pipeline(steps = [("preprocessor", preprocessor), ("classifier", classifier)])
    pipe.fit(X_train, y_train)
    y_predicted = pipe.predict(X_validate)
    accuracy = accuracy_score(y_validate, y_predicted)
    print(f"{name} Accuracy: {accuracy:.4f}")

    scores = cross_val_score(pipe, X, y, cv = 5, scoring = "accuracy")

    print(f"{name}")
    print("Scores:", scores)
    print("Mean accuracy:", scores.mean())
    print("Std:", scores.std())
    print()

param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__learning_rate": [0.01, 0.05, 0.1],
    "classifier__max_depth": [2, 3, 4]
}

grid = GridSearchCV(
    pipe, 
    param_grid,
    cv = 5,
    scoring = "accuracy",
    n_jobs = -1
)

grid.fit(X, y)
print("Best parameters:", grid.best_params_)
print("Best CV score:", grid.best_score_)

best_model = grid.best_estimator_
importances = best_model.named_steps["classifier"].feature_importances_
feature_names = preprocessor.get_feature_names_out()
print(feature_names)

plt.bar(range(len(importances)), importances)
plt.title("Feature Importance")
plt.show()