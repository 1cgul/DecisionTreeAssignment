"""
Part 3: Evaluating the Model

This script:
1. Trains the decision tree model using the training set
2. Applies pruning techniques and compares results with and without pruning
3. Evaluates the model using accuracy, precision, recall, and F1-score
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from decision_tree import DecisionTree

print("=" * 70)
print("Part 3: Evaluating the Model")
print("=" * 70)

# Load preprocessed data from Part 2
print("\n1. Loading Preprocessed Data...")
X_train = np.load('X_train_wine.npy')
X_test = np.load('X_test_wine.npy')
y_train = np.load('y_train_wine.npy')
y_test = np.load('y_test_wine.npy')

print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set: {X_test.shape[0]} samples")
print(f"   Number of features: {X_train.shape[1]}")
print(f"   Number of classes: {len(np.unique(y_train))}")

# Function to evaluate model
def evaluate_model(y_true, y_pred, model_name):
    """Evaluate model and return metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print(f"\n   {model_name} Results:")
    print(f"   {'-' * 50}")
    print(f"   Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1-Score:  {f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'predictions': y_pred
    }

# ============================================================================
# Model 1: Decision Tree WITHOUT Pruning (minimal constraints)
# ============================================================================
print("\n" + "=" * 70)
print("2. Training Decision Tree WITHOUT Pruning")
print("=" * 70)
print("   Parameters: max_depth=None, min_samples_split=2, post_prune=False")

tree_no_prune = DecisionTree(
    max_depth=None,           # No depth limit
    min_samples_split=2,      # Minimum to split
    min_samples_leaf=1,       # Minimum in leaf
    min_impurity_decrease=0.0,
    post_prune=False
)

tree_no_prune.fit(X_train, y_train)
y_pred_no_prune = tree_no_prune.predict(X_test)
results_no_prune = evaluate_model(y_test, y_pred_no_prune, "No Pruning")

print("\n   Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_no_prune))
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_no_prune, 
                          target_names=['Class 0', 'Class 1', 'Class 2']))

# ============================================================================
# Model 2: Decision Tree WITH Pre-pruning Only
# ============================================================================
print("\n" + "=" * 70)
print("3. Training Decision Tree WITH Pre-pruning Only")
print("=" * 70)
print("   Parameters: max_depth=5, min_samples_split=5, min_samples_leaf=2, post_prune=False")

tree_pre_prune = DecisionTree(
    max_depth=5,             # Limit tree depth
    min_samples_split=5,      # Require more samples to split
    min_samples_leaf=2,       # Require minimum samples in leaves
    min_impurity_decrease=0.0,
    post_prune=False
)

tree_pre_prune.fit(X_train, y_train)
y_pred_pre_prune = tree_pre_prune.predict(X_test)
results_pre_prune = evaluate_model(y_test, y_pred_pre_prune, "Pre-pruning Only")

print("\n   Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_pre_prune))
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_pre_prune, 
                          target_names=['Class 0', 'Class 1', 'Class 2']))

# ============================================================================
# Model 3: Decision Tree WITH Post-pruning Only
# ============================================================================
print("\n" + "=" * 70)
print("4. Training Decision Tree WITH Post-pruning Only")
print("=" * 70)
print("   Parameters: max_depth=None, post_prune=True, validation_split=0.2")

tree_post_prune = DecisionTree(
    max_depth=None,          # No depth limit initially
    min_samples_split=2,
    min_samples_leaf=1,
    min_impurity_decrease=0.0,
    post_prune=True,         # Enable post-pruning
    validation_split=0.2     # Use 20% of training data for validation
)

tree_post_prune.fit(X_train, y_train)
y_pred_post_prune = tree_post_prune.predict(X_test)
results_post_prune = evaluate_model(y_test, y_pred_post_prune, "Post-pruning Only")

print("\n   Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_post_prune))
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_post_prune, 
                          target_names=['Class 0', 'Class 1', 'Class 2']))

# ============================================================================
# Model 4: Decision Tree WITH Both Pre-pruning and Post-pruning
# ============================================================================
print("\n" + "=" * 70)
print("5. Training Decision Tree WITH Both Pre-pruning and Post-pruning")
print("=" * 70)
print("   Parameters: max_depth=8, min_samples_split=3, post_prune=True")

tree_both_prune = DecisionTree(
    max_depth=8,             # Moderate depth limit
    min_samples_split=3,     # Moderate split requirement
    min_samples_leaf=1,
    min_impurity_decrease=0.0,
    post_prune=True,         # Also apply post-pruning
    validation_split=0.2
)

tree_both_prune.fit(X_train, y_train)
y_pred_both_prune = tree_both_prune.predict(X_test)
results_both_prune = evaluate_model(y_test, y_pred_both_prune, "Both Pre & Post-pruning")

print("\n   Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_both_prune))
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_both_prune, 
                          target_names=['Class 0', 'Class 1', 'Class 2']))

# ============================================================================
# Comparison Summary
# ============================================================================
print("\n" + "=" * 70)
print("6. Comparison Summary: Pruning Techniques")
print("=" * 70)

comparison_data = [
    ("No Pruning", results_no_prune),
    ("Pre-pruning Only", results_pre_prune),
    ("Post-pruning Only", results_post_prune),
    ("Both Pre & Post-pruning", results_both_prune)
]

print(f"\n{'Model':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 70)

for name, results in comparison_data:
    print(f"{name:<30} {results['accuracy']:<12.4f} {results['precision']:<12.4f} "
          f"{results['recall']:<12.4f} {results['f1']:<12.4f}")

# Find best model
best_model = max(comparison_data, key=lambda x: x[1]['f1'])
print(f"\nBest Model (by F1-Score): {best_model[0]}")
print(f"  Accuracy:  {best_model[1]['accuracy']:.4f}")
print(f"  Precision: {best_model[1]['precision']:.4f}")
print(f"  Recall:    {best_model[1]['recall']:.4f}")
print(f"  F1-Score:  {best_model[1]['f1']:.4f}")

# Analysis
print("\n" + "=" * 70)
print("7. Analysis of Pruning Impact")
print("=" * 70)

print("\nKey Observations:")
print(f"  - No Pruning vs Pre-pruning: "
      f"Accuracy change: {results_pre_prune['accuracy'] - results_no_prune['accuracy']:+.4f}")
print(f"  - No Pruning vs Post-pruning: "
      f"Accuracy change: {results_post_prune['accuracy'] - results_no_prune['accuracy']:+.4f}")
print(f"  - No Pruning vs Both: "
      f"Accuracy change: {results_both_prune['accuracy'] - results_no_prune['accuracy']:+.4f}")

print("\n" + "=" * 70)
print("Part 3 Complete!")
print("=" * 70)
print("\nSummary:")
print("  [X] Trained decision tree models with different pruning strategies")
print("  [X] Compared results with and without pruning")
print("  [X] Evaluated models using accuracy, precision, recall, and F1-score")
print("  [X] Generated confusion matrices and classification reports")
print("\nThe models are ready for Part 4 (comparison with sklearn)!")

