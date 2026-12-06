import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/data.csv", header=None)
print("Samples per sign:")
print(df[0].value_counts(), "\n")

# Consecutive frames look almost identical, so a random split would give fake-high
# accuracy. Instead, for each sign, train on the first 80% of its rows and test
# on the last 20% (the frames recorded last).
train_idx, test_idx = [], []
for label, idx in df.groupby(0).groups.items():
    idx = list(idx)
    cut = int(len(idx) * 0.8)
    train_idx += idx[:cut]
    test_idx += idx[cut:]

Xtr, ytr = df.loc[train_idx, 1:].values, df.loc[train_idx, 0].values
Xte, yte = df.loc[test_idx, 1:].values, df.loc[test_idx, 0].values

clf = RandomForestClassifier(n_estimators=300, random_state=42)
clf.fit(Xtr, ytr)

pred = clf.predict(Xte)
print(classification_report(yte, pred))
print("Confusion matrix (rows = true, columns = predicted):")
print(clf.classes_)
print(confusion_matrix(yte, pred, labels=clf.classes_))

# Retrain on ALL data for the final model
clf.fit(df.loc[:, 1:].values, df[0].values)
joblib.dump(clf, "model.pkl")
print("\nSaved model.pkl with signs:", list(clf.classes_))