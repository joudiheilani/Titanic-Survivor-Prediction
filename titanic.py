import pandas as pd

train_df = pd.read_csv("train.csv")

# PassengerId  Survived  Pclass  Name  Sex  Age  SibSp  Parch  Ticket  Fare  Cabin  Embarked

target = "Survived"

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

X = train_df[features]

y = train_df[target]

print(X)
print(y)