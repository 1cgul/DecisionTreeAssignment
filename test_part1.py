"""
Test script for Part 1: Decision Tree Implementation
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from decision_tree import DecisionTree

# Load Iris dataset for testing
print("=" * 60)
print("Part 1: Testing Decision Tree Implementation")
print("=" * 60)

iris = load_iris()
X, y = iris.data, iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"\nDataset: Iris")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"Number of features: {X.shape[1]}")
print(f"Number of classes: {len(np.unique(y))}")

# Test 1: Basic Decision Tree with pre-pruning
print("\n" + "-" * 60)
print("Test 1: Decision Tree with Pre-pruning")
print("-" * 60)

tree1 = DecisionTree(
    max_depth=5,
    min_samples_split=2,
    min_samples_leaf=1,
    post_prune=False
)

tree1.fit(X_train, y_train)
predictions1 = tree1.predict(X_test)
accuracy1 = np.mean(predictions1 == y_test)

print(f"Accuracy: {accuracy1:.4f}")
print(f"Number of correct predictions: {np.sum(predictions1 == y_test)}/{len(y_test)}")

# Test 2: Decision Tree with post-pruning
print("\n" + "-" * 60)
print("Test 2: Decision Tree with Post-pruning")
print("-" * 60)

tree2 = DecisionTree(
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    post_prune=True,
    validation_split=0.2
)

tree2.fit(X_train, y_train)
predictions2 = tree2.predict(X_test)
accuracy2 = np.mean(predictions2 == y_test)

print(f"Accuracy: {accuracy2:.4f}")
print(f"Number of correct predictions: {np.sum(predictions2 == y_test)}/{len(y_test)}")

# Test 3: Decision Tree with strict pre-pruning
print("\n" + "-" * 60)
print("Test 3: Decision Tree with Strict Pre-pruning")
print("-" * 60)

tree3 = DecisionTree(
    max_depth=3,
    min_samples_split=10,
    min_samples_leaf=5,
    post_prune=False
)

tree3.fit(X_train, y_train)
predictions3 = tree3.predict(X_test)
accuracy3 = np.mean(predictions3 == y_test)

print(f"Accuracy: {accuracy3:.4f}")
print(f"Number of correct predictions: {np.sum(predictions3 == y_test)}/{len(y_test)}")

print("\n" + "=" * 60)
print("Part 1 Implementation Complete!")
print("=" * 60)
print("\nThe DecisionTree class includes:")
print("  [X] Node class for tree structure")
print("  [X] fit() method for training")
print("  [X] _grow_tree() for recursive tree building")
print("  [X] _best_split() for finding optimal splits")
print("  [X] _entropy() for information gain calculation")
print("  [X] predict() for making predictions")
print("  [X] Pre-pruning (min_samples_split, min_samples_leaf, max_depth)")
print("  [X] Post-pruning (validation-based)")

