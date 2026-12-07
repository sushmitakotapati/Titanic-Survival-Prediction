import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("train.csv")

# Handle missing values
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna("Unknown")

# Label Encoding
label_encoder = LabelEncoder()
df["Sex_Encoded"] = label_encoder.fit_transform(df["Sex"])

# One-Hot Encoding
df = pd.get_dummies(df, columns=["Embarked"], dtype=int)

# Age Distribution Visualization
plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=30, kde=True)
plt.title("Titanic Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.savefig("age_distribution.png")
plt.show()

# Save cleaned dataset
df.to_csv("titanic_cleaned.csv", index=False)

print("Cleaned dataset saved successfully!")
print("Final dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())