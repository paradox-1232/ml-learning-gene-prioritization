# Machine Learning Classification of Gene Function (Simulated Biological Data)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split    
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Simulate some data
np.random.seed(42)
n = 200

data = pd.DataFrame({
    'gene_length': np.random.randint(500, 5000, n),
    'gc_content': np.random.uniform(0.3, 0.7, n),
    'expression': np.random.uniform(0, 100, n),
})

#Create lables (simple rule)
data['important_gene'] = (
    (data['gene_length'] > 2000) & 
    (data['expression'] > 50)
).astype(int)

#Features and labels
X = data[['gene_length', 'gc_content', 'expression']]
y = data['important_gene']

#Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

#Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

#Predict
y_pred = model.predict(X_test)

#Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))
print("Model Accuracy:", accuracy)

#Plot feature importance
importance = model.feature_importances_
features = X.columns

plt.bar(features, importance)
plt.title("Feature Importance")
plt.savefig("feature_importance.png")
plt.show()


