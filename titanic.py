import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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