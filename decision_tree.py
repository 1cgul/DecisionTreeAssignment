import numpy as np
from collections import Counter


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
        """
        Compute entropy to measure information gain.
        
        Args:
            y: Array of class labels
            
        Returns:
            Entropy value
        """
        if len(y) == 0:
            return 0
        
        # Count occurrences of each class
        counts = Counter(y)
        probabilities = np.array([count / len(y) for count in counts.values()])
        
        # Avoid log(0) by filtering out zero probabilities
        probabilities = probabilities[probabilities > 0]
        
        if len(probabilities) == 0:
            return 0
        
        # Calculate entropy: -sum(p * log2(p))
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy
    
    def _information_gain(self, y, y_left, y_right):
        """
        Calculate information gain from a split.
        
        Args:
            y: Parent node labels
            y_left: Left child labels
            y_right: Right child labels
            
        Returns:
            Information gain value
        """
        parent_entropy = self._entropy(y)
        
        # Weighted average of child entropies
        n = len(y)
        n_left = len(y_left)
        n_right = len(y_right)
        
        if n == 0:
            return 0
        
        child_entropy = (n_left / n) * self._entropy(y_left) + (n_right / n) * self._entropy(y_right)
        
        # Information gain = parent entropy - weighted child entropy
        information_gain = parent_entropy - child_entropy
        
        return information_gain
    
    def _best_split(self, X, y):
        """
        Determine the best feature and threshold for splitting.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Tuple of (best_feature, best_threshold, best_gain) or (None, None, -1) if no split improves
        """
        best_feature = None
        best_threshold = None
        best_gain = -1
        
        n_samples, n_features = X.shape
        
        # Try each feature
        for feature_idx in range(n_features):
            # Get unique values for this feature
            feature_values = np.unique(X[:, feature_idx])
            
            # Try each possible threshold (midpoint between consecutive values)
            for i in range(len(feature_values) - 1):
                threshold = (feature_values[i] + feature_values[i + 1]) / 2
                
                # Split the data
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                # Skip if split doesn't meet minimum samples requirement
                if len(y_left) < self.min_samples_leaf or len(y_right) < self.min_samples_leaf:
                    continue
                
                # Calculate information gain
                gain = self._information_gain(y, y_left, y_right)
                
                # Check if this is the best split so far
                if gain > best_gain and gain >= self.min_impurity_decrease:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gain
    
    def _grow_tree(self, X, y, depth=0):
        """
        Recursively split the dataset to build the tree.
        
        Args:
            X: Feature matrix
            y: Target labels
            depth: Current depth of the tree
            
        Returns:
            Root node of the subtree
        """
        n_samples = len(y)
        n_classes = len(np.unique(y))
        
        # Pre-pruning conditions: stop if any of these are met
        # 1. All samples belong to the same class
        if n_classes == 1:
            return Node(value=y[0])
        
        # 2. Maximum depth reached
        if self.max_depth is not None and depth >= self.max_depth:
            # Return leaf node with most common class
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)
        
        # 3. Not enough samples to split
        if n_samples < self.min_samples_split:
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)
        
        # Find the best split
        best_feature, best_threshold, best_gain = self._best_split(X, y)
        
        # If no good split found (pre-pruning)
        if best_feature is None or best_gain <= 0:
            most_common = Counter(y).most_common(1)[0][0]
            return Node(value=most_common)
        
        # Split the data
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask
        
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[right_mask], y[right_mask]
        
        # Recursively grow left and right subtrees
        left_child = self._grow_tree(X_left, y_left, depth + 1)
        right_child = self._grow_tree(X_right, y_right, depth + 1)
        
        # Create internal node
        return Node(
            feature=best_feature,
            threshold=best_threshold,
            left=left_child,
            right=right_child
        )
    
    def _predict_sample(self, x, node):
        """
        Predict a single sample by traversing the tree.
        
        Args:
            x: Single feature vector
            node: Current node in the tree
            
        Returns:
            Predicted class label
        """
        # If leaf node, return its value
        if node.value is not None:
            return node.value
        
        # Traverse left or right based on threshold
        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)
    
    def _prune_tree(self, node, X_val, y_val):
        """
        Post-prune the tree using validation set.
        
        Args:
            node: Current node to consider pruning
            X_val: Validation feature matrix
            y_val: Validation labels
            
        Returns:
            Pruned node
        """
        # If leaf node, return as is
        if node.value is not None:
            return node
        
        # Prune left and right subtrees first
        node.left = self._prune_tree(node.left, X_val, y_val)
        node.right = self._prune_tree(node.right, X_val, y_val)
        
        # If both children are leaves, consider pruning this node
        if node.left.value is not None and node.right.value is not None:
            # Calculate accuracy with current split
            predictions_split = []
            for x in X_val:
                if x[node.feature] <= node.threshold:
                    predictions_split.append(node.left.value)
                else:
                    predictions_split.append(node.right.value)
            accuracy_split = np.mean(np.array(predictions_split) == y_val)
            
            # Calculate accuracy if we convert this to a leaf
            most_common = Counter(y_val).most_common(1)[0][0]
            accuracy_leaf = np.mean(np.full(len(y_val), most_common) == y_val)
            
            # If leaf performs better or equal, prune
            if accuracy_leaf >= accuracy_split:
                return Node(value=most_common)
        
        return node
    
    def fit(self, X, y):
        """
        Train the decision tree using a given dataset.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
        """
        X = np.array(X)
        y = np.array(y)
        
        # Store metadata
        self.n_features_ = X.shape[1]
        self.n_classes_ = len(np.unique(y))
        
        # Split data for validation if post-pruning is enabled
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
        
        # Grow the tree
        self.root = self._grow_tree(X_train, y_train)
        
        # Apply post-pruning if enabled
        if self.post_prune and X_val is not None:
            self.root = self._prune_tree(self.root, X_val, y_val)
    
    def predict(self, X):
        """
        Predict labels for given inputs by traversing the tree.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Array of predicted class labels
        """
        X = np.array(X)
        predictions = []
        
        for x in X:
            predictions.append(self._predict_sample(x, self.root))
        
        return np.array(predictions)

