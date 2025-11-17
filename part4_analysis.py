"""
Part 4: Analysis and Discussion

This script:
1. Compares our custom DecisionTree with sklearn.tree.DecisionTreeClassifier
2. Analyzes the impact of pruning techniques on accuracy and overfitting
3. Suggests improvements to enhance the model's performance
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from decision_tree import DecisionTree

print("=" * 70)
print("Part 4: Analysis and Discussion")
print("=" * 70)

# Load preprocessed data
print("\n1. Loading Preprocessed Data...")
X_train = np.load('X_train_wine.npy')
X_test = np.load('X_test_wine.npy')
y_train = np.load('y_train_wine.npy')
y_test = np.load('y_test_wine.npy')

print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set: {X_test.shape[0]} samples")

# ============================================================================
# Comparison with sklearn DecisionTreeClassifier
# ============================================================================
print("\n" + "=" * 70)
print("2. Comparison with sklearn.tree.DecisionTreeClassifier")
print("=" * 70)

# Test different configurations
configurations = [
    {
        'name': 'No Pruning (sklearn)',
        'custom_params': {'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'post_prune': False},
        'sklearn_params': {'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1}
    },
    {
        'name': 'Pre-pruning (sklearn)',
        'custom_params': {'max_depth': 5, 'min_samples_split': 5, 'min_samples_leaf': 2, 'post_prune': False},
        'sklearn_params': {'max_depth': 5, 'min_samples_split': 5, 'min_samples_leaf': 2}
    },
    {
        'name': 'Moderate Pruning (sklearn)',
        'custom_params': {'max_depth': 8, 'min_samples_split': 3, 'min_samples_leaf': 1, 'post_prune': False},
        'sklearn_params': {'max_depth': 8, 'min_samples_split': 3, 'min_samples_leaf': 1}
    }
]

results_comparison = []

for config in configurations:
    print(f"\n   Configuration: {config['name']}")
    print("-" * 70)
    
    # Our custom DecisionTree
    custom_tree = DecisionTree(**config['custom_params'])
    custom_tree.fit(X_train, y_train)
    y_pred_custom = custom_tree.predict(X_test)
    
    custom_accuracy = accuracy_score(y_test, y_pred_custom)
    custom_precision = precision_score(y_test, y_pred_custom, average='weighted', zero_division=0)
    custom_recall = recall_score(y_test, y_pred_custom, average='weighted', zero_division=0)
    custom_f1 = f1_score(y_test, y_pred_custom, average='weighted', zero_division=0)
    
    # sklearn DecisionTreeClassifier
    sklearn_tree = DecisionTreeClassifier(random_state=42, **config['sklearn_params'])
    sklearn_tree.fit(X_train, y_train)
    y_pred_sklearn = sklearn_tree.predict(X_test)
    
    sklearn_accuracy = accuracy_score(y_test, y_pred_sklearn)
    sklearn_precision = precision_score(y_test, y_pred_sklearn, average='weighted', zero_division=0)
    sklearn_recall = recall_score(y_test, y_pred_sklearn, average='weighted', zero_division=0)
    sklearn_f1 = f1_score(y_test, y_pred_sklearn, average='weighted', zero_division=0)
    
    print(f"   Custom DecisionTree:")
    print(f"      Accuracy:  {custom_accuracy:.4f}")
    print(f"      Precision: {custom_precision:.4f}")
    print(f"      Recall:    {custom_recall:.4f}")
    print(f"      F1-Score:  {custom_f1:.4f}")
    
    print(f"\n   sklearn DecisionTreeClassifier:")
    print(f"      Accuracy:  {sklearn_accuracy:.4f}")
    print(f"      Precision: {sklearn_precision:.4f}")
    print(f"      Recall:    {sklearn_recall:.4f}")
    print(f"      F1-Score:  {sklearn_f1:.4f}")
    
    print(f"\n   Difference (Custom - sklearn):")
    print(f"      Accuracy:  {custom_accuracy - sklearn_accuracy:+.4f}")
    print(f"      Precision: {custom_precision - sklearn_precision:+.4f}")
    print(f"      Recall:    {custom_recall - sklearn_recall:+.4f}")
    print(f"      F1-Score:  {custom_f1 - sklearn_f1:+.4f}")
    
    results_comparison.append({
        'config': config['name'],
        'custom': {'accuracy': custom_accuracy, 'precision': custom_precision, 
                   'recall': custom_recall, 'f1': custom_f1},
        'sklearn': {'accuracy': sklearn_accuracy, 'precision': sklearn_precision,
                    'recall': sklearn_recall, 'f1': sklearn_f1}
    })

# Summary table
print("\n" + "=" * 70)
print("3. Summary Comparison Table")
print("=" * 70)
print(f"\n{'Configuration':<30} {'Model':<20} {'Accuracy':<12} {'F1-Score':<12}")
print("-" * 70)

for result in results_comparison:
    print(f"{result['config']:<30} {'Custom':<20} {result['custom']['accuracy']:<12.4f} {result['custom']['f1']:<12.4f}")
    print(f"{'':<30} {'sklearn':<20} {result['sklearn']['accuracy']:<12.4f} {result['sklearn']['f1']:<12.4f}")
    print("-" * 70)

# ============================================================================
# Analyzing Pruning Impact on Overfitting
# ============================================================================
print("\n" + "=" * 70)
print("4. Analyzing Impact of Pruning Techniques on Overfitting")
print("=" * 70)

# Train models with different pruning levels
pruning_configs = [
    {'name': 'No Pruning', 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'post_prune': False},
    {'name': 'Light Pre-pruning', 'max_depth': 10, 'min_samples_split': 3, 'min_samples_leaf': 1, 'post_prune': False},
    {'name': 'Moderate Pre-pruning', 'max_depth': 5, 'min_samples_split': 5, 'min_samples_leaf': 2, 'post_prune': False},
    {'name': 'Strict Pre-pruning', 'max_depth': 3, 'min_samples_split': 10, 'min_samples_leaf': 5, 'post_prune': False},
    {'name': 'Post-pruning Only', 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'post_prune': True, 'validation_split': 0.2},
    {'name': 'Both Pruning', 'max_depth': 8, 'min_samples_split': 3, 'min_samples_leaf': 1, 'post_prune': True, 'validation_split': 0.2}
]

pruning_results = []

for config in pruning_configs:
    tree = DecisionTree(**{k: v for k, v in config.items() if k != 'name'})
    tree.fit(X_train, y_train)
    
    train_pred = tree.predict(X_train)
    test_pred = tree.predict(X_test)
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    
    # Overfitting indicator: large gap between train and test accuracy
    overfitting_gap = train_acc - test_acc
    
    pruning_results.append({
        'name': config['name'],
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'overfitting_gap': overfitting_gap
    })

print(f"\n{'Pruning Strategy':<25} {'Train Acc':<12} {'Test Acc':<12} {'Overfitting Gap':<15}")
print("-" * 70)

for result in pruning_results:
    print(f"{result['name']:<25} {result['train_accuracy']:<12.4f} {result['test_accuracy']:<12.4f} {result['overfitting_gap']:<15.4f}")

# Find best balance (low overfitting, good test accuracy)
best_balance = min(pruning_results, key=lambda x: abs(x['overfitting_gap']) + (1 - x['test_accuracy']))
print(f"\nBest Balance (low overfitting, good accuracy): {best_balance['name']}")
print(f"  Train Accuracy: {best_balance['train_accuracy']:.4f}")
print(f"  Test Accuracy:  {best_balance['test_accuracy']:.4f}")
print(f"  Overfitting Gap: {best_balance['overfitting_gap']:.4f}")

# ============================================================================
# Detailed Analysis and Insights
# ============================================================================
print("\n" + "=" * 70)
print("5. Detailed Analysis and Insights")
print("=" * 70)

print("\nA. Impact of Pruning Techniques:")
print("   " + "-" * 66)
print("   1. Pre-pruning (Early Stopping):")
print("      - Stops tree growth before it becomes too complex")
print("      - Reduces overfitting by limiting tree depth and requiring")
print("        minimum samples for splits")
print("      - Trade-off: May underfit if constraints are too strict")
print("      - Best for: Preventing overfitting during training")
print()
print("   2. Post-pruning (Pruning After Training):")
print("      - Allows tree to grow fully, then removes unnecessary branches")
print("      - Uses validation set to determine which branches to prune")
print("      - Can maintain good accuracy while reducing complexity")
print("      - Best for: Fine-tuning after initial training")
print()
print("   3. Combined Approach:")
print("      - Uses both pre and post-pruning for maximum control")
print("      - Pre-pruning sets initial constraints")
print("      - Post-pruning further refines the tree")
print("      - Best for: Complex datasets requiring careful tuning")

print("\nB. Overfitting Analysis:")
print("   " + "-" * 66)
no_prune_gap = pruning_results[0]['overfitting_gap']
moderate_gap = next(r['overfitting_gap'] for r in pruning_results if r['name'] == 'Moderate Pre-pruning')
post_gap = next(r['overfitting_gap'] for r in pruning_results if r['name'] == 'Post-pruning Only')

print(f"   - No Pruning Overfitting Gap: {no_prune_gap:.4f}")
print(f"   - Moderate Pre-pruning Gap: {moderate_gap:.4f}")
print(f"   - Post-pruning Gap: {post_gap:.4f}")
print()
if no_prune_gap > moderate_gap:
    print("   -> Pre-pruning effectively reduces overfitting")
if post_gap < no_prune_gap:
    print("   -> Post-pruning also helps reduce overfitting")
print("   -> Smaller gap indicates better generalization to unseen data")

print("\nC. Comparison with sklearn:")
print("   " + "-" * 66)
avg_custom_acc = np.mean([r['custom']['accuracy'] for r in results_comparison])
avg_sklearn_acc = np.mean([r['sklearn']['accuracy'] for r in results_comparison])
print(f"   - Average Custom Model Accuracy: {avg_custom_acc:.4f}")
print(f"   - Average sklearn Model Accuracy: {avg_sklearn_acc:.4f}")
print(f"   - Performance Difference: {avg_custom_acc - avg_sklearn_acc:+.4f}")
print()
if abs(avg_custom_acc - avg_sklearn_acc) < 0.05:
    print("   -> Our custom implementation performs comparably to sklearn!")
else:
    print("   -> There are differences, likely due to:")
    print("     * Different splitting criteria (entropy vs gini)")
    print("     * Different threshold selection methods")
    print("     * Implementation details in tree construction")

# ============================================================================
# Suggested Improvements
# ============================================================================
print("\n" + "=" * 70)
print("6. Suggested Improvements to Enhance Model Performance")
print("=" * 70)

print("\nA. Algorithm Improvements:")
print("   " + "-" * 66)
print("   1. Implement Gini Impurity as Alternative Splitting Criterion:")
print("      - Currently using entropy, but Gini can be faster")
print("      - Allow users to choose between entropy and Gini")
print("      - Gini: 1 - sum(p_i^2), faster computation")
print()
print("   2. Optimize Threshold Selection:")
print("      - Currently tests all midpoints between consecutive values")
print("      - Could use percentiles or random sampling for large datasets")
print("      - Implement early stopping if no improvement found")
print()
print("   3. Add Support for Categorical Features:")
print("      - Currently handles only numerical features")
print("      - Implement one-hot encoding or target encoding")
print("      - Add categorical split logic")
print()
print("   4. Implement Cost-Complexity Pruning (CCP):")
print("      - More sophisticated than current post-pruning")
print("      - Uses alpha parameter to balance tree complexity and accuracy")
print("      - Similar to sklearn's ccp_alpha parameter")
print()
print("   5. Add Feature Importance Calculation:")
print("      - Track how often each feature is used for splitting")
print("      - Calculate importance based on information gain")
print("      - Useful for feature selection and interpretability")

print("\nB. Performance Optimizations:")
print("   " + "-" * 66)
print("   1. Vectorize Prediction:")
print("      - Current predict() uses loop over samples")
print("      - Could batch predictions for better performance")
print()
print("   2. Parallel Tree Construction:")
print("      - For large datasets, parallelize split evaluation")
print("      - Use multiprocessing for feature threshold testing")
print()
print("   3. Memory Optimization:")
print("      - Store only necessary node information")
print("      - Use more efficient data structures")

print("\nC. Model Enhancements:")
print("   " + "-" * 66)
print("   1. Support for Regression:")
print("      - Extend to handle continuous target variables")
print("      - Use variance reduction instead of entropy")
print()
print("   2. Ensemble Methods:")
print("      - Implement Random Forest (multiple trees)")
print("      - Implement Gradient Boosting")
print()
print("   3. Hyperparameter Tuning:")
print("      - Add GridSearchCV or RandomSearchCV support")
print("      - Implement cross-validation for better evaluation")
print()
print("   4. Visualization:")
print("      - Add tree visualization (like sklearn's plot_tree)")
print("      - Export to Graphviz format")
print("      - Print tree structure in text format")

print("\nD. Robustness Improvements:")
print("   " + "-" * 66)
print("   1. Handle Missing Values:")
print("      - Implement surrogate splits")
print("      - Use feature imputation strategies")
print()
print("   2. Handle Imbalanced Classes:")
print("      - Add class_weight parameter")
print("      - Implement SMOTE or other balancing techniques")
print()
print("   3. Better Validation Strategy:")
print("      - Use k-fold cross-validation for post-pruning")
print("      - More robust than single validation split")

print("\n" + "=" * 70)
print("Part 4 Complete!")
print("=" * 70)
print("\nSummary:")
print("  [X] Compared custom DecisionTree with sklearn DecisionTreeClassifier")
print("  [X] Analyzed impact of pruning techniques on accuracy and overfitting")
print("  [X] Provided detailed insights and suggested improvements")
print("\nAll parts of the assignment are now complete!")

