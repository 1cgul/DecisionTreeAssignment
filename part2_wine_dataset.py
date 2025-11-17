"""
Part 2: Working with a Different Dataset (Wine Dataset)

This script:
1. Loads the Wine dataset from sklearn
2. Preprocesses the data (handles missing values, encodes categorical variables, etc.)
3. Splits the dataset into training and testing sets
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from decision_tree import DecisionTree

print("=" * 70)
print("Part 2: Working with Wine Dataset")
print("=" * 70)

# Step 1: Load the Wine dataset
print("\n1. Loading Wine Dataset...")
wine = load_wine()
X, y = wine.data, wine.target

print(f"   Dataset shape: {X.shape}")
print(f"   Number of features: {X.shape[1]}")
print(f"   Number of samples: {X.shape[0]}")
print(f"   Number of classes: {len(np.unique(y))}")
print(f"   Feature names: {wine.feature_names}")
print(f"   Target names: {wine.target_names}")

# Convert to DataFrame for easier inspection
df = pd.DataFrame(X, columns=wine.feature_names)
df['target'] = y

print("\n2. Dataset Overview:")
print(f"   First few rows:")
print(df.head())
print(f"\n   Dataset info:")
print(df.info())
print(f"\n   Missing values per column:")
print(df.isnull().sum())
print(f"\n   Class distribution:")
print(df['target'].value_counts().sort_index())

# Step 2: Preprocess the dataset
print("\n3. Preprocessing the Dataset...")

# Check for missing values
missing_values = df.isnull().sum().sum()
if missing_values > 0:
    print(f"   Found {missing_values} missing values. Handling them...")
    # Fill missing values with median (for numerical features)
    df = df.fillna(df.median())
else:
    print("   No missing values found. Dataset is clean!")

# The Wine dataset has no categorical variables that need encoding
# All features are already numerical (floating point)
print("   All features are numerical. No encoding needed.")

# Optional: Standardize features (though decision trees don't require it)
# We'll keep the original features as decision trees work well with raw values
print("   Keeping original feature values (decision trees don't require scaling).")

# Extract features and target
X_processed = df.drop('target', axis=1).values
y_processed = df['target'].values

print(f"\n   Processed data shape: {X_processed.shape}")
print(f"   Processed target shape: {y_processed.shape}")

# Step 3: Split the dataset into training and testing sets
print("\n4. Splitting Dataset into Training and Testing Sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X_processed, 
    y_processed, 
    test_size=0.3,  # 30% for testing
    random_state=42,
    stratify=y_processed  # Maintain class distribution in splits
)

print(f"   Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X_processed)*100:.1f}%)")
print(f"   Testing set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X_processed)*100:.1f}%)")
print(f"   Training class distribution:")
unique_train, counts_train = np.unique(y_train, return_counts=True)
for cls, count in zip(unique_train, counts_train):
    print(f"      Class {cls} ({wine.target_names[cls]}): {count} samples")
print(f"   Testing class distribution:")
unique_test, counts_test = np.unique(y_test, return_counts=True)
for cls, count in zip(unique_test, counts_test):
    print(f"      Class {cls} ({wine.target_names[cls]}): {count} samples")

# Quick test: Train a simple decision tree to verify everything works
print("\n5. Quick Test: Training Decision Tree...")
tree_test = DecisionTree(max_depth=5, min_samples_split=2, min_samples_leaf=1)
tree_test.fit(X_train, y_train)
predictions = tree_test.predict(X_test)
accuracy = np.mean(predictions == y_test)
print(f"   Test accuracy: {accuracy:.4f} ({np.sum(predictions == y_test)}/{len(y_test)} correct)")

print("\n" + "=" * 70)
print("Part 2 Complete!")
print("=" * 70)
print("\nSummary:")
print("  [X] Dataset loaded: Wine dataset (178 samples, 13 features, 3 classes)")
print("  [X] Preprocessing: Checked for missing values (none found)")
print("  [X] Preprocessing: Verified all features are numerical")
print("  [X] Data split: 70% training, 30% testing with stratification")
print("\nThe preprocessed data is ready for Part 3 (model training and evaluation)!")

# Save the preprocessed data for use in Part 3
print("\nSaving preprocessed data...")
np.save('X_train_wine.npy', X_train)
np.save('X_test_wine.npy', X_test)
np.save('y_train_wine.npy', y_train)
np.save('y_test_wine.npy', y_test)
print("Saved files:")
print("  - X_train_wine.npy")
print("  - X_test_wine.npy")
print("  - y_train_wine.npy")
print("  - y_test_wine.npy")

