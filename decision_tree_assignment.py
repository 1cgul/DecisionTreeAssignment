"""
Decision Tree Assignment - Complete Implementation

This script contains all required components:
1. Decision Tree class implementation (Node and DecisionTree)
2. Data preprocessing code
3. Training and evaluation code
4. Pruning techniques (pre-pruning and post-pruning)
5. Comparison with sklearn DecisionTreeClassifier

All parts of the assignment are included in this single file.
"""

import numpy as np
import pandas as pd
from collections import Counter
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

# ============================================================================
# PART 1: DECISION TREE IMPLEMENTATION
# ============================================================================

class Node:
    """Represents a decision node in the tree."""
    
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        """
        Initialize a node.
        
        Args:
            feature: Index of the feature used for splitting (None for leaf nodes)
            threshold: Threshold value for splitting (None for leaf nodes)
            left: Left child node (None for leaf nodes)
            right: Right child node (None for leaf nodes)
            value: Class label if this is a leaf node (None for internal nodes)
        """
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # Class label for leaf nodes


class DecisionTree:
    """Decision Tree classifier with pre-pruning and post-pruning capabilities."""
    
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1, 
                 min_impurity_decrease=0.0, post_prune=False, validation_split=0.2):
        """
        Initialize the Decision Tree.
        
        Args:
            max_depth: Maximum depth of the tree (None for no limit)
            min_samples_split: Minimum number of samples required to split a node (pre-pruning)
            min_samples_leaf: Minimum number of samples required in a leaf node (pre-pruning)
            min_impurity_decrease: Minimum decrease in impurity required for a split (pre-pruning)
            post_prune: Whether to apply post-pruning
            validation_split: Fraction of data to use for validation (for post-pruning)
        """
        self.root = None
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.post_prune = post_prune
        self.validation_split = validation_split
        self.n_classes_ = None
        self.n_features_ = None
    
    def _entropy(self, y):
        """Compute entropy to measure information gain."""
        if len(y) == 0:
            return 0
        
        counts = Counter(y)
        probabilities = np.array([count / len(y) for count in counts.values()])
        probabilities = probabilities[probabilities > 0]
        
        if len(probabilities) == 0:
            return 0
        
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy
    
    def _information_gain(self, y, y_left, y_right):
        """Calculate information gain from a split."""
        parent_entropy = self._entropy(y)
        n = len(y)
        n_left = len(y_left)
        n_right = len(y_right)
        
        if n == 0:
            return 0
        
        child_entropy = (n_left / n) * self._entropy(y_left) + (n_right / n) * self._entropy(y_right)
        information_gain = parent_entropy - child_entropy
        return information_gain
    
    def _best_split(self, X, y):
        """Determine the best feature and threshold for splitting."""
        best_feature = None
        best_threshold = None
        best_gain = -1
        
        n_samples, n_features = X.shape
        
        for feature_idx in range(n_features):
            feature_values = np.unique(X[:, feature_idx])
            
            for i in range(len(feature_values) - 1):
                threshold = (feature_values[i] + feature_values[i + 1]) / 2
                
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                if len(y_left) < self.min_samples_leaf or len(y_right) < self.min_samples_leaf:
                    continue
                
                gain = self._information_gain(y, y_left, y_right)
                
                if gain > best_gain and gain >= self.min_impurity_decrease:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _grow_tree(self, X, y, depth=0):
        """Recursively split the dataset to build the tree."""
        n_samples = len(y)
        n_classes = len(np.unique(y))
        
        # Pre-pruning conditions
        if n_classes == 1:
            return Node(value=y[0])
        
        if self.max_depth is not None and depth >= self.max_depth:
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)
        
        if n_samples < self.min_samples_split:
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)
        
        best_feature, best_threshold, best_gain = self._best_split(X, y)
        
        if best_feature is None or best_gain <= 0:
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)
        
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask
        
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[right_mask], y[right_mask]
        
        left_child = self._grow_tree(X_left, y_left, depth + 1)
        right_child = self._grow_tree(X_right, y_right, depth + 1)
        
        return Node(
            feature=best_feature,
            threshold=best_threshold,
            left=left_child,
            right=right_child
        )
    
    def _predict_sample(self, x, node):
        """Predict a single sample by traversing the tree."""
        if node.value is not None:
            return node.value
        
        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)
    
    def _prune_tree(self, node, X_val, y_val):
        """Post-prune the tree using validation set."""
        if node.value is not None:
            return node
        
        node.left = self._prune_tree(node.left, X_val, y_val)
        node.right = self._prune_tree(node.right, X_val, y_val)
        
        if node.left.value is not None and node.right.value is not None:
            predictions_split = []
            for x in X_val:
                if x[node.feature] <= node.threshold:
                    predictions_split.append(node.left.value)
                else:
                    predictions_split.append(node.right.value)
            accuracy_split = np.mean(np.array(predictions_split) == y_val)
            
            most_common = Counter(y_val).most_common(1)[0][0]
            accuracy_leaf = np.mean(np.full(len(y_val), most_common) == y_val)
            
            if accuracy_leaf >= accuracy_split:
                return Node(value=most_common)
        
        return node
    
    def fit(self, X, y):
        """Train the decision tree using a given dataset."""
        X = np.array(X)
        y = np.array(y)
        
        self.n_features_ = X.shape[1]
        self.n_classes_ = len(np.unique(y))
        
        if self.post_prune and self.validation_split > 0:
            n_samples = len(X)
            n_val = int(n_samples * self.validation_split)
            indices = np.random.permutation(n_samples)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            
            X_train = X[train_indices]
            y_train = y[train_indices]
            X_val = X[val_indices]
            y_val = y[val_indices]
        else:
            X_train = X
            y_train = y
            X_val = None
            y_val = None
        
        self.root = self._grow_tree(X_train, y_train)
        
        if self.post_prune and X_val is not None:
            self.root = self._prune_tree(self.root, X_val, y_val)
    
    def predict(self, X):
        """Predict labels for given inputs by traversing the tree."""
        X = np.array(X)
        predictions = []
        
        for x in X:
            predictions.append(self._predict_sample(x, self.root))
        
        return np.array(predictions)


# ============================================================================
# PART 2: DATA PREPROCESSING
# ============================================================================

def preprocess_data():
    """Load and preprocess the Wine dataset."""
    print("=" * 70)
    print("PART 2: Data Preprocessing")
    print("=" * 70)
    
    # Load Wine dataset
    wine = load_wine()
    X, y = wine.data, wine.target
    
    print(f"\nDataset: Wine")
    print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}, Classes: {len(np.unique(y))}")
    
    # Check for missing values
    df = pd.DataFrame(X, columns=wine.feature_names)
    df['target'] = y
    
    missing_values = df.isnull().sum().sum()
    print(f"\nMissing values: {missing_values}")
    
    if missing_values > 0:
        df = df.fillna(df.median())
        print("  -> Filled missing values with median")
    
    # All features are numerical, no encoding needed
    print("  -> All features are numerical (no encoding needed)")
    
    # Split dataset
    X_processed = df.drop('target', axis=1).values
    y_processed = df['target'].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_processed, test_size=0.3, random_state=42, stratify=y_processed
    )
    
    print(f"\nTrain/Test Split: {len(X_train)}/{len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test


# ============================================================================
# PART 3: MODEL TRAINING AND EVALUATION
# ============================================================================

def evaluate_model(y_true, y_pred, model_name):
    """Evaluate model and return metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print(f"\n{model_name}:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}


def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train models with different pruning strategies and evaluate."""
    print("\n" + "=" * 70)
    print("PART 3: Model Training and Evaluation")
    print("=" * 70)
    
    results = {}
    
    # Model 1: No Pruning
    print("\n1. Training without pruning...")
    tree1 = DecisionTree(max_depth=None, min_samples_split=2, post_prune=False)
    tree1.fit(X_train, y_train)
    y_pred1 = tree1.predict(X_test)
    results['No Pruning'] = evaluate_model(y_test, y_pred1, "No Pruning")
    
    # Model 2: Pre-pruning Only
    print("\n2. Training with pre-pruning...")
    tree2 = DecisionTree(max_depth=5, min_samples_split=5, min_samples_leaf=2, post_prune=False)
    tree2.fit(X_train, y_train)
    y_pred2 = tree2.predict(X_test)
    results['Pre-pruning'] = evaluate_model(y_test, y_pred2, "Pre-pruning Only")
    
    # Model 3: Post-pruning Only
    print("\n3. Training with post-pruning...")
    tree3 = DecisionTree(max_depth=None, post_prune=True, validation_split=0.2)
    tree3.fit(X_train, y_train)
    y_pred3 = tree3.predict(X_test)
    results['Post-pruning'] = evaluate_model(y_test, y_pred3, "Post-pruning Only")
    
    # Model 4: Both Pruning
    print("\n4. Training with both pre and post-pruning...")
    tree4 = DecisionTree(max_depth=8, min_samples_split=3, post_prune=True, validation_split=0.2)
    tree4.fit(X_train, y_train)
    y_pred4 = tree4.predict(X_test)
    results['Both'] = evaluate_model(y_test, y_pred4, "Both Pre & Post-pruning")
    
    # Summary
    print("\n" + "-" * 70)
    print("Summary Comparison:")
    print(f"{'Model':<20} {'Accuracy':<12} {'F1-Score':<12}")
    print("-" * 70)
    for name, metrics in results.items():
        print(f"{name:<20} {metrics['accuracy']:<12.4f} {metrics['f1']:<12.4f}")
    
    return results


# ============================================================================
# PART 4: COMPARISON WITH SKLEARN
# ============================================================================

def compare_with_sklearn(X_train, X_test, y_train, y_test):
    """Compare custom DecisionTree with sklearn's DecisionTreeClassifier."""
    print("\n" + "=" * 70)
    print("PART 4: Comparison with sklearn DecisionTreeClassifier")
    print("=" * 70)
    
    # Custom model
    custom_tree = DecisionTree(max_depth=5, min_samples_split=2, post_prune=False)
    custom_tree.fit(X_train, y_train)
    y_pred_custom = custom_tree.predict(X_test)
    
    custom_acc = accuracy_score(y_test, y_pred_custom)
    custom_f1 = f1_score(y_test, y_pred_custom, average='weighted', zero_division=0)
    
    # sklearn model
    sklearn_tree = DecisionTreeClassifier(max_depth=5, min_samples_split=2, random_state=42)
    sklearn_tree.fit(X_train, y_train)
    y_pred_sklearn = sklearn_tree.predict(X_test)
    
    sklearn_acc = accuracy_score(y_test, y_pred_sklearn)
    sklearn_f1 = f1_score(y_test, y_pred_sklearn, average='weighted', zero_division=0)
    
    print(f"\nCustom DecisionTree:")
    print(f"  Accuracy: {custom_acc:.4f}, F1-Score: {custom_f1:.4f}")
    
    print(f"\nsklearn DecisionTreeClassifier:")
    print(f"  Accuracy: {sklearn_acc:.4f}, F1-Score: {sklearn_f1:.4f}")
    
    print(f"\nDifference:")
    print(f"  Accuracy: {custom_acc - sklearn_acc:+.4f}")
    print(f"  F1-Score: {custom_f1 - sklearn_f1:+.4f}")
    
    # Overfitting analysis
    print("\n" + "-" * 70)
    print("Overfitting Analysis:")
    print("-" * 70)
    
    # Train accuracy
    y_pred_train_custom = custom_tree.predict(X_train)
    train_acc_custom = accuracy_score(y_train, y_pred_train_custom)
    overfitting_gap_custom = train_acc_custom - custom_acc
    
    y_pred_train_sklearn = sklearn_tree.predict(X_train)
    train_acc_sklearn = accuracy_score(y_train, y_pred_train_sklearn)
    overfitting_gap_sklearn = train_acc_sklearn - sklearn_acc
    
    print(f"Custom Model:")
    print(f"  Train Accuracy: {train_acc_custom:.4f}")
    print(f"  Test Accuracy:  {custom_acc:.4f}")
    print(f"  Overfitting Gap: {overfitting_gap_custom:.4f}")
    
    print(f"\nsklearn Model:")
    print(f"  Train Accuracy: {train_acc_sklearn:.4f}")
    print(f"  Test Accuracy:  {sklearn_acc:.4f}")
    print(f"  Overfitting Gap: {overfitting_gap_sklearn:.4f}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("DECISION TREE ASSIGNMENT - COMPLETE IMPLEMENTATION")
    print("=" * 70)
    
    # Part 2: Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data()
    
    # Part 3: Train and evaluate
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Part 4: Compare with sklearn
    compare_with_sklearn(X_train, X_test, y_train, y_test)
    
    print("\n" + "=" * 70)
    print("ASSIGNMENT COMPLETE!")
    print("=" * 70)
    print("\nThis script contains:")
    print("  [X] Decision Tree class implementation (Node and DecisionTree)")
    print("  [X] Data preprocessing code")
    print("  [X] Training and evaluation code")
    print("  [X] Pruning techniques (pre-pruning and post-pruning)")
    print("  [X] Comparison with sklearn DecisionTreeClassifier")

