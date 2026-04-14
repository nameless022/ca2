import pandas as pd
import numpy as np

data = {
    'PassengerId': range(1, 101),
    'Survived': np.random.randint(0, 2, 100),
    'Pclass': np.random.randint(1, 4, 100),
    'Sex': np.random.choice(['male', 'female'], 100),
    'Age': np.random.choice([np.nan, 20, 30, 40, 50], 100),
    'Fare': np.random.uniform(10, 100, 100),
    'Embarked': np.random.choice(['S', 'C', 'Q', np.nan], 100)
}
df = pd.DataFrame(data)
df.to_csv('titanic_synthetic.csv', index=False)
print("Synthetic Titanic dataset created!")