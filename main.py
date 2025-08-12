# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("/synthetic_dna_dataset.csv")  # Load the CSV file into a pandas DataFrame

# Inspect data structure and content
print(df.head())           # Display first few rows
print(df.info())           # Get info on data types and missing values
print(df.describe())       # Show summary statistics for numeric columns

# Define target variable and features
target_col = "Disease_Risk"
X = df.drop(columns=["Disease_Risk", "Sample_ID", "Sequence"])  # Drop target and ID/sequence columns from features
y = df[target_col]                                             # Assign target variable

# Identify numeric and categorical features
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object", "category"]).columns

print("Numeric Features:", numeric_features.tolist())
print("Categorical Features:", categorical_features.tolist())

# Preprocessing for numeric features: median imputation and scaling
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),        # Fill missing values with median
    ("scaler", StandardScaler())                          # Standardize features
])

# Preprocessing for categorical features: most frequent imputation and one-hot encoding
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")), # Fill missing values with most frequent value
    ("encoder", OneHotEncoder(handle_unknown="ignore"))   # One-hot encode categorical variables
])

# Combine preprocessing steps for all columns
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Define machine learning model
model = RandomForestClassifier(random_state=42)

# Full ML pipeline: preprocessing + classification
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", model)
])

# Split data into train and test sets (80/20 split, stratified on target variable)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define hyperparameter grid for RandomForest
param_grid = {
    "classifier__n_estimators": [100, 200],      # Number of trees
    "classifier__max_depth": [None, 10, 20],     # Maximum tree depth
    "classifier__min_samples_split": [2, 5],     # Min samples required to split a node
    "classifier__min_samples_leaf": [1, 2]       # Min samples required at a leaf node
}

# Grid search with cross-validation
grid_search = GridSearchCV(
    pipeline, param_grid, cv=5, n_jobs=-1, scoring="accuracy", verbose=2
)

# Fit model to training data
grid_search.fit(X_train, y_train)

# Print best parameters and best cross-validated accuracy
print("\nBest Parameters:", grid_search.best_params_)
print("Best CV Accuracy:", grid_search.best_score_)

# Evaluate best model on test set
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))  # Precision, recall, f1-score, support for each class

# Compute confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=best_model.classes_)

# Get expanded feature names (for one-hot encoded categorical vars)
cat_features_expanded = list(
    best_model.named_steps["preprocessor"]
    .transformers_[1][1]
    .named_steps["encoder"]
    .get_feature_names_out(categorical_features)
)

all_feature_names = list(numeric_features) + cat_features_expanded

# Extract and plot top 20 feature importances
importances = best_model.named_steps["classifier"].feature_importances_
feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=False)

plt.figure(figsize=(10,6))
feat_imp.head(20).plot(kind="bar")
plt.title("Top 20 Feature Importances")
plt.ylabel("Importance")
plt.show()

# Plot class distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df, x=target_col)
plt.title("Class Distribution")
plt.xlabel(target_col)
plt.ylabel("Count")
plt.show()

# Show heatmap of correlations between numeric features
plt.figure(figsize=(10,8))
sns.heatmap(df.select_dtypes(include=["number"]).corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features")
plt.show()

# Plot confusion matrix
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=best_model.classes_,
            yticklabels=best_model.classes_)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# Boxplot for GC_Content per class
plt.figure(figsize=(12,6))
sns.boxplot(data=df, x=target_col, y="GC_Content")
plt.title("GC Content Distribution Across Classes")
plt.show()

# Violin plot for Sequence_Length per class
plt.figure(figsize=(12,6))
sns.violinplot(data=df, x=target_col, y="Sequence_Length")
plt.title("Sequence Length Distribution by Disease Risk")
plt.show()

# Pairplot to visualize numeric feature relationships by class
sns.pairplot(df, vars=numeric_features, hue=target_col, diag_kind='kde', corner=True, plot_kws={'alpha':0.6})
plt.suptitle("Pairplot of Numeric Features Colored by Disease Risk", y=1.02)
plt.show()
