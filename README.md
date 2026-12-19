
# DigitLens 

**A handwritten digit recognition web application powered by a Convolutional Neural Network (CNN) built with PyTorch.**

DigitLens allows users to upload an image of a handwritten digit (0–9) and receive a prediction along with class-wise confidence scores.

##  Live Demo

[Try DigitLens](https://digitlens-cidsfejqnwpuvh38pgpam6.streamlit.app/)

##  Features

- Upload handwritten digit images.
- Image preprocessing: grayscale conversion, background inversion when needed, digit cropping, resizing, and centering.
- CNN-based digit classification using PyTorch.
- Display the predicted digit and its softmax confidence score.
- Visualize class-wise prediction scores.
- Interactive web interface built with Streamlit.

##  Model Architecture

DigitLens uses a Convolutional Neural Network trained on the MNIST dataset.

The various layers and their configurations are as follows:
-  Input : 1 × 28 × 28 grayscale image |
-  Convolution 1 : 1 → 32 filters, 3 × 3 kernel |
-  Activation : ReLU |
-  Max Pooling : 2 × 2 |
-  Convolution 2 : 32 → 64 filters, 3 × 3 kernel |
-  Activation : ReLU |
-  Max Pooling : 2 × 2 |
-  Flatten : 64 × 7 × 7 = 3136 |
-  Fully Connected : 3136 → 10 |
-  Output : 10 digit classes (0–9) |

##  Dataset and Performance

- **Dataset:** MNIST handwritten digits
- **Training samples:** 50,000
- **Validation samples:** 10,000
- **Test samples:** 10,000
- **Optimizer:** Adam
- **Learning rate:** 0.001
- **Loss function:** Cross Entropy Loss
- **Batch size:** 64
- **Training epochs:** 5
- **Test accuracy:** 98.82%

The final model was evaluated on the separate MNIST test set.

##  Tech Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Pandas
- Streamlit

##  Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/sitaranaik/DigitLens.git
   cd DigitLens
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:

   ```bash
   streamlit run app.py
   ```

##  Limitations

- The model is trained on MNIST, so its benchmark accuracy does not represent guaranteed accuracy on arbitrary real-world handwriting.
- Predictions can be affected by handwriting style, image quality, digit alignment, and background.
- Displayed softmax scores are model confidence scores, not guaranteed probabilities of correctness.

##  Author

**Sitara Naik**

B.Tech Computer Science and Engineering
