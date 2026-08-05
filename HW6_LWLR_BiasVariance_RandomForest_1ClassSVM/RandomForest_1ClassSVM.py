from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeClassifier, plot_tree

# set random seed
seed = 42

# Feature names taken from spambase.names so the CART plot is meaningful.
FEATURE_NAMES = [
    "word_freq_make", "word_freq_address", "word_freq_all", "word_freq_3d",
    "word_freq_our", "word_freq_over", "word_freq_remove", "word_freq_internet",
    "word_freq_order", "word_freq_mail", "word_freq_receive", "word_freq_will",
    "word_freq_people", "word_freq_report", "word_freq_addresses", "word_freq_free",
    "word_freq_business", "word_freq_email", "word_freq_you", "word_freq_credit",
    "word_freq_your", "word_freq_font", "word_freq_000", "word_freq_money",
    "word_freq_hp", "word_freq_hpl", "word_freq_george", "word_freq_650",
    "word_freq_lab", "word_freq_labs", "word_freq_telnet", "word_freq_857",
    "word_freq_data", "word_freq_415", "word_freq_85", "word_freq_technology",
    "word_freq_1999", "word_freq_parts", "word_freq_pm", "word_freq_direct",
    "word_freq_cs", "word_freq_meeting", "word_freq_original", "word_freq_project",
    "word_freq_re", "word_freq_edu", "word_freq_table", "word_freq_conference",
    "char_freq_semicolon", "char_freq_parenthesis", "char_freq_bracket",
    "char_freq_exclamation", "char_freq_dollar", "char_freq_hash",
    "capital_run_length_average", "capital_run_length_longest", "capital_run_length_total",
]

def load_data():
    print(f"Loading data...")
    df = pd.read_csv("data/spambase.data", header=None)
    df.columns = FEATURE_NAMES + ["is_spam"]
    # Fill in missing values with 0
    df = df.fillna(0)
    # Convert to Numpy arrays
    X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df["is_spam"].astype(int).to_numpy()
    return X, y

def train_cart(X_train, X_test, y_train, y_test):
    '''
    Train a CART (Classification and Regression Trees) model.
    '''
    print("Training CART...")
    cart_model = DecisionTreeClassifier(
        criterion="gini", 
        min_samples_split=5,
        random_state=seed,
    )
    cart_model.fit(X_train, y_train)
    cart_error = 1.0 - accuracy_score(y_test, cart_model.predict(X_test))
    return cart_model, cart_error

def plot_cart(cart_model, feature_names):
    '''
    Plot the trained CART model.
    '''
    # creating a large figure to accommodate the tree
    plt.figure(figsize=(40, 20))
    plot_tree(
        cart_model,
        feature_names=feature_names,
        class_names=["not spam", "spam"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title(f"CART (full) Decision Tree", fontsize=24) 
    plt.savefig("cart_decision_tree.png", dpi=300)
    plt.close()

def random_forest(X_train, X_test, y_train, y_test, counts):
    '''
    Train a Random Forest model.
    '''
    print("Training Random Forest...")
    errors = []
    for n_trees in counts:
        rf_model = RandomForestClassifier(
            n_estimators=n_trees, 
            random_state=seed,
            #oob_score=True, # use out-of-bag samples to estimate the generalization accuracy
            n_jobs=-1,
        ) 
        rf_model.fit(X_train, y_train)
        rf_error = 1.0 - accuracy_score(y_test, rf_model.predict(X_test))
        errors.append(rf_error)

    return counts, errors

def plot_rf_curve(counts, rf_errors, cart_error):
    '''
    Plot the Random Forest error curve.
    '''
    plt.figure(figsize=(10, 6))
    # plot the Random Forest test error curve
    plt.plot(counts, rf_errors, marker='o', label='Random Forest Test Error')

    # plot the constant CART test error line
    plt.axhline(y=cart_error, color='r', linestyle='--', label='CART Test Error') 

    plt.xlabel('Number of Trees in Random Forest')
    plt.ylabel('Misclassification Error Rate')
    plt.title('Random Forest vs. CART Performance') 
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("random_forest_error_curve.png", dpi=300)
    plt.close()

def mtry_scan(X_train, X_test, y_train, y_test, feature_counts, ntrees=270):
    '''
    Scan different mtry (max_features) values, referred to as v or mtry, for Random Forest.
    '''
    print("Running Random Forest sensitivity scan for max_features (v)...")
    results = []
    for m in feature_counts:
        rf_model = RandomForestClassifier(
            n_estimators=ntrees,
            max_features=m,
            random_state=seed,
            n_jobs=-1,
            oob_score=True #required for plotting OOB error
        )
        rf_model.fit(X_train, y_train)
        # Calculate test error
        rf_error = 1.0 - accuracy_score(y_test, rf_model.predict(X_test))
        # Calculate out-of-bag error
        oob_error = 1.0 - rf_model.oob_score_
        results.append((m, rf_error, oob_error))

    return results

def plot_mtry(results):
    '''
    Plot the Random Forest sensitivity to max_features (v).
    '''
    ms = [r[0] for r in results]
    test_errors = [r[1] for r in results]
    oob_errors = [r[2] for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(ms, test_errors, marker='o', label='Test Error')
    plt.plot(ms, oob_errors, marker='s', label='OOB Error')

    plt.xlabel('v (Number of Variables Selected at Each Split)')
    plt.ylabel('Misclassification Error Rate')
    plt.title('Random Forest Sensitivity to max_features (v)')
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("random_forest_mtry_sensitivity.png", dpi=300)
    plt.close()

def one_class_svm_test(X_train, X_test, y_train, y_test):
    '''
    Train and evaluate a One-Class SVM model.
    '''
    print("Training One-Class SVM...")
    # The data must be scaled, as SVM is highly sensitive to feature scaling:
    # scaling both training and test data using the same scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Extract all non-spam emails from the training data and train the model only on these samples
    # (y_train ==0): boolean mask for non-spam class
    X_train_non_spam = X_train_scaled[y_train == 0]
    print(f"  Training One-Class SVM on {X_train_non_spam.shape[0]} non-spam samples...")

    # Tune hyperparameters to find the best model
    # searching for best nu and gamma values
    grid_nu = [0.01, 0.05, 0.1, 0.15]
    grid_gamma = ['scale', 0.001, 0.01, 0.1]

    best_params = {}
    best_val_error = float('inf')
    best_model = None

    for nu in grid_nu:
        for gamma in grid_gamma:
            # train One-Class SVM
            oc_svm = OneClassSVM(nu=nu, kernel='rbf', gamma=gamma)
            oc_svm.fit(X_train_non_spam)

            # SELECT model using full TRAINING set 
            # model.preditct returns -1 for outliers (spam) and 1 for inliers (non-spam) -> mapping to 0 (non-spam) and 1 (spam)
            train_pred = np.where(oc_svm.predict(X_train_scaled) == -1, 1, 0)
            val_error = 1.0 - accuracy_score(y_train, train_pred)

            # save the model if best
            if val_error < best_val_error:
                best_val_error = val_error
                best_params = {'nu': nu, 'gamma': gamma}
                best_model = oc_svm
    print(f"  Best One-Class SVM params TRAIN: nu={best_params['nu']}, gamma={best_params['gamma']}, training error={best_val_error:.4f}")

    # EVALUATE the best model on the test set
    test_pred = np.where(best_model.predict(X_test_scaled) == -1, 1, 0)
    test_error = 1.0 - accuracy_score(y_test, test_pred)
    print(f"  One-Class SVM TEST error: {test_error:.4f}")

    return best_params, best_val_error, test_error

if __name__ == "__main__": 

    X, y = load_data()
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    # --- 3.1 CART Model ---
    cart_model, cart_error = train_cart(X_train, X_test, y_train, y_test) 
    print(f"CART test error: {cart_error:.4f}\n")
    plot_cart(cart_model, FEATURE_NAMES)

    # --- 3.2 Random Forest Model ---
    tree_counts = list(range(10, 301, 10))  # from 10 to 300 trees in steps of 10
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    # calculate the error for each tree count
    counts, rf_errors = random_forest(X_train, X_test, y_train, y_test, tree_counts)
    # plot the Random Forest error curve against CART error
    plot_rf_curve(counts, rf_errors, cart_error)
    # Random Forest results summary
    rf_results_df = pd.DataFrame({
        'Number of Trees': counts,
        'Test Error': rf_errors
    })
    # Set the index to be the number of trees for clarity
    rf_results_df.set_index('Number of Trees', inplace=True)
    print(rf_results_df)
    

    # --- 3.3 Random Forest Sensitivity to max_features (v) ---
    total_features = X_train.shape[1]
    mtry_values = [1, 2, 3, 4, 8, 10, 15, 20, 30, 40, total_features]
    mtry_results = mtry_scan(X_train, X_test, y_train, y_test, mtry_values)
    plot_mtry(mtry_results)

    print("\n--- Sensitivity Analysis Summary ---")
    print("  v | Test Error | OOB Error")
    print("---------------------------------")
    for m, test_err, oob_err in mtry_results:
        print(f" {m:2d} | {test_err:10.4f} | {oob_err:9.4f}")
   
    # --- 3.4 One-Class SVM Model ---
    svm_params, svm_train_error, svm_test_error = one_class_svm_test(X_train, X_test, y_train, y_test)