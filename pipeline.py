import pandas as pd

# Load dataset
df = pd.read_csv('titanic_synthetic.csv')

# Inspect structure
print(df.info())
print(df.head())
# Handle missing values
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Encode categorical data
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)
import seaborn as sns
import matplotlib.pyplot as plt

# Analyze distributions
sns.histplot(df['Fare'])
plt.title("Fare Distribution")
plt.show()

# Analyze relationships
print(df.corr()['Survived'])
sns.histplot(df['Fare'], kde=True)
plt.title('Distribution of Passenger Fare')
plt.show()

# 2. Analyze Relationships (Correlation with Survived)
# Note: We drop PassengerId as it's just an index and not a feature
numeric_df = df.drop(columns=['PassengerId'])
correlation = numeric_df.corr()
print("\nCorrelation with Survived:")
print(correlation['Survived'].sort_values(ascending=False))
df['FamilySize'] = (df['Fare'] / 10).astype(int) + 1 
print("\nFeature Engineering: Added 'FamilySize' column.")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Prepare data
X = df.drop(['Survived', 'PassengerId'], axis=1)
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
print("\nModel Training: RandomForest model trained.")
from sklearn.metrics import accuracy_score, classification_report

# Predictions
y_pred = model.predict(X_test)

# Results
print("\nModel Evaluation:")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred)}")
print(classification_report(y_test, y_pred))