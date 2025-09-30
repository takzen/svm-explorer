# Interactive SVM Explorer

### An interactive educational tool built with Streamlit to visualize and understand the behavior of Support Vector Machine (SVM) classifiers.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python) ![Streamlit](https://img.shields.io/badge/Streamlit-1.50.0-orange?logo=streamlit) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.2-blue?logo=scikit-learn) ![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10.6-blue)

## 🚀 Overview

This project provides a hands-on, visual approach to understanding one of the most powerful classical machine learning algorithms: the Support Vector Machine (SVM). Instead of just reading about concepts like **kernels**, **regularization (C parameter)**, and **decision boundaries**, this application allows users to manipulate these parameters in real-time and instantly see their impact.

The application serves as a "sandbox" for both synthetic and real-world datasets, demonstrating how different SVM configurations perform on various data distributions. It's a senior-level project that showcases a deep understanding of core ML algorithms, data visualization, and the creation of valuable analytical tools.

## ✨ Key Features & Techniques

*   **Deep Algorithmic Insight:** The project goes beyond a simple `model.fit()`. It demonstrates a clear understanding of key SVM hyperparameters like `C` (regularization), `gamma`, and `degree`, and the crucial role of the **kernel trick**.
*   **Interactive Real-Time Visualization:** The core feature. As the user adjusts parameters via sliders and dropdowns, the application immediately retrains the SVM and redraws the **decision boundary**, providing instant visual feedback.
*   **Support for Multiple Datasets:** Users can switch between:
    *   **Synthetic Datasets (`Moons`, `Circles`, `Blobs`):** Perfectly illustrate the strengths and weaknesses of different kernels on non-linearly separable data.
    *   **Real-World Dataset (`Iris`):** Demonstrates the application's ability to handle multi-class, multi-dimensional data and allows the user to select which 2D feature projection to visualize.
*   **Consistent and Honest Evaluation:** The displayed accuracy metric is always calculated on a held-out test set and is **100% consistent** with the model being visualized. This demonstrates a professional and transparent approach to model evaluation.
*   **Clean and Modular Code:** The application is built in a single, well-structured Streamlit script, with helper functions for plotting and data loading to ensure readability and maintainability.

## 🛠️ How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/takzen/svm-explorer.git
    cd svm-explorer
    ```

2.  **Create a virtual environment and install dependencies:**
    ```bash
    # Create and activate the virtual environment
    uv venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    # Install the required packages
    uv pip install streamlit scikit-learn numpy matplotlib
    ```

3.  **Run the Streamlit Application:**
    ```bash
    streamlit run app.py
    ```
    The application will open in your web browser.

## 🖼️ Application Showcase

| 1. User Selects a Dataset and Parameters | 2. Instant Decision Boundary Visualization |
| :---: | :---: |
| ![SVM Controls](images/01_svm_controls.png) | ![Decision Boundary Visualization](images/02_svm_visualization.png) |
| *The user interactively chooses a dataset and tunes the SVM kernel, C, and gamma parameters.* | *The plot immediately updates to show the new decision boundary, test points, and the resulting accuracy score.* |