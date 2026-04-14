import pandas as pd

# Load dataset
df = pd.read_csv('titanic_synthetic.csv')

# Inspect structure
print(df.info())
print(df.head())