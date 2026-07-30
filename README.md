# Handwritten Digit Recognition using Artificial Neural Networks (ANN)

**Author:** Aditya Shukla

**Registration Number:** 23BAI10155

**Application Number:** IN26011099

**Batch Number:** 1(A)

**Email ID:** aditya.23bai10155.@vitbhopal.ac.in

## Objective
The objective of this project is to build an Artificial Neural Network (ANN) using TensorFlow/Keras to classify handwritten digits (0–9) from the MNIST dataset, simulating an automated postal-code digit recognition system.

## Dataset Link
- [Kaggle: MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)

## Libraries Used
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `tensorflow` / `keras`

## Methodology
1. **Data Understanding**: Loaded `mnist_train.csv` (60,000 rows) and `mnist_test.csv` (10,000 rows), each with 785 columns (`label` + 784 pixel values). Identified the 784 pixel columns as input features and `label` as the target. Displayed a sample digit image using Matplotlib.
2. **Data Preprocessing**:
   - Checked for missing values (none found).
   - Separated features (pixels) from the target (`label`).
   - Normalized pixel values from the 0–255 range to 0–1.
   - Split the provided training file into an 80% training / 20% validation set (the dataset already ships with a separate held-out test file, which was kept fully untouched for final evaluation).
   - One-Hot Encoded the target labels for categorical crossentropy training.
3. **Model Development**: Built a Sequential ANN — Input layer, Hidden Layer 1 (128 neurons, ReLU), Hidden Layer 2 (64 neurons, ReLU), Output layer (10 neurons, Softmax) — compiled with the Adam optimizer, categorical crossentropy loss, and accuracy metric. Trained for 10 epochs.
4. **Model Evaluation**: Evaluated on the untouched test set using Test Accuracy, Confusion Matrix, and Classification Report, and plotted Accuracy vs Epoch and Loss vs Epoch curves.

## Model Architecture
| Layer | Neurons | Activation |
|-------|---------|------------|
| Input | 784 | — |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output | 10 | Softmax |

**Optimizer:** Adam · **Loss:** Categorical Crossentropy · **Epochs:** 10

## Results
- **Test Accuracy:** 97.69%
- **Test Loss:** 0.0792
- **Weighted F1-Score:** 0.98

The model performs strongly across all 10 digit classes, with per-class F1-scores ranging from 0.96 to 0.99. The most frequent confusions occur between visually similar digit pairs (e.g. 4 vs 9, 3 vs 5), visible in the Confusion Matrix.

## Conclusion
This project built an Artificial Neural Network with two hidden layers (128 and 64 neurons, ReLU activations) and a 10-neuron softmax output layer to classify handwritten digits from the MNIST dataset, reaching 97.69% test accuracy after just 10 epochs. The hidden layers are what let the network go beyond a simple linear classifier: each hidden layer learns increasingly abstract combinations of pixel patterns (edges, curves, loops) that make the final digit boundaries separable, whereas a network with no hidden layers could only draw straight-line decision boundaries in pixel space. A key advantage of Deep Learning over traditional Machine Learning here is that the ANN learns useful features directly from raw pixel values, without requiring hand-engineered features the way classical models (like SVM or Decision Trees) often do. A key limitation of ANN is that it treats the image as a flat vector of 784 independent pixels, discarding the 2D spatial structure of the digit entirely; architectures like Convolutional Neural Networks (CNNs) are built specifically to exploit that spatial structure and typically outperform a plain ANN on image tasks like this one.
