import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# column names
cols = [
    "age","sex","cp","trestbps","chol","fbs",
    "restecg","thalach","exang","oldpeak",
    "slope","ca","thal","target"
]

# ✅ load dataset ONCE
df = pd.read_csv(r"C:\Users\salon\Desktop\project\Multimodal_CDSS_Project\dataset\heart+disease\heart.csv", names=cols)

# ✅ clean data
df.replace('?', np.nan, inplace=True)
df = df.apply(pd.to_numeric)
df.fillna(df.mean(), inplace=True)

# ✅ convert target to binary
df["target"] = df["target"].apply(lambda x: 1 if x > 0 else 0)

# split
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# evaluation
pred = model.predict(X_test)
print("✅ EHR Accuracy:", accuracy_score(y_test, pred))

# save model
joblib.dump(model, "ehr_model.pkl")
print("✅ EHR model saved!")