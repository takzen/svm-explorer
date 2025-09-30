# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, make_blobs, load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- Page Configuration ---
st.set_page_config(page_title="SVM Explorer", layout="wide")
st.title("🚀 Interactive SVM Explorer")

# --- Helper function to plot the decision boundary ---
def plot_decision_boundary(X_train, y_train, X_test, y_test, model, ax):
    """
    Plots the decision boundary. Model is trained on X_train.
    Plot shows the test points on the background of the boundary.
    """
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='viridis', edgecolors='k', s=60, marker='o', label='Test data')
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='viridis', edgecolors='k', s=30, alpha=0.3, marker='P', label='Train data')
    ax.legend()

# --- Sidebar for Controls ---
st.sidebar.header("Control Panel")
dataset_name = st.sidebar.selectbox("Select Dataset", ("Moons", "Circles", "Blobs", "Iris"))
kernel = st.sidebar.selectbox("Select Kernel", ("linear", "poly", "rbf", "sigmoid"), index=2)
C = st.sidebar.slider("C Parameter (Regularization)", 0.01, 10.0, 1.0, 0.01)

degree = 3
gamma = 'auto'
if kernel == "poly":
    degree = st.sidebar.slider("Polynomial Degree", 1, 5, 3)
if kernel in ["rbf", "poly", "sigmoid"]:
    gamma = st.sidebar.select_slider("Gamma Parameter", ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10, 100], value='auto')

# --- Data Generation and Preparation ---
@st.cache_data
def get_dataset(name):
    """Load or generate dataset."""
    if name == "Moons":
        return make_moons(n_samples=200, noise=0.2, random_state=42)
    elif name == "Circles":
        return make_circles(n_samples=200, noise=0.1, factor=0.5, random_state=42)
    elif name == "Iris":
        iris = load_iris()
        return iris.data, iris.target
    else: # Blobs
        return make_blobs(n_samples=200, centers=2, n_features=2, cluster_std=1.5, random_state=42)

X_full, y = get_dataset(dataset_name)
X = X_full # By default, X is the full dataset

feature_names = []
num_features = X.shape[1]
if dataset_name == "Iris":
    feature_names = load_iris().feature_names
    st.sidebar.subheader("Iris Feature Selection for 2D View")
    x_axis_feat = st.sidebar.selectbox("Feature for X-axis", feature_names, index=0)
    y_axis_feat = st.sidebar.selectbox("Feature for Y-axis", feature_names, index=1)
    
    x_idx = feature_names.index(x_axis_feat)
    y_idx = feature_names.index(y_axis_feat)
    
    # --- UNIFIED LOGIC: We only work on the 2 selected features ---
    X = X_full[:, [x_idx, y_idx]]
    num_features = X.shape[1]

# --- Split, Train, Evaluate (The CONSISTENT Way) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

params = {"C": C, "kernel": kernel}
if kernel == "poly":
    params["degree"] = degree
if kernel in ["rbf", "poly", "sigmoid"]:
    params["gamma"] = gamma

# --- ONE MODEL TO RULE THEM ALL ---
# The model is now trained ONLY on the data being displayed.
model = SVC(**params)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# --- Main App Layout ---
col1, col2 = st.columns([0.6, 0.4])

with col1:
    st.subheader("Decision Boundary Visualization")
    fig, ax = plt.subplots()
    
    plot_decision_boundary(X_train, y_train, X_test, y_test, model, ax)
    
    if dataset_name == "Iris":
        ax.set_xlabel(x_axis_feat)
        ax.set_ylabel(y_axis_feat)
    else:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        
    ax.grid(False)
    st.pyplot(fig)
    
with col2:
    st.subheader("Results & Parameters")
    st.write(f"**Model trained on {num_features} selected features.**")
    # This accuracy now PERFECTLY matches the visualization
    st.metric(label="Accuracy on Visible Test Set", value=f"{accuracy:.2%}")
    
    st.write("---")
    st.write("**Model Parameters:**")
    st.json(params)