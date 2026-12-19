
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import pandas as pd

# -------------------------
# PAGE CONFIGURATION
# -------------------------

st.set_page_config(
    page_title="DigitLens | AI Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# -------------------------
# DEVICE
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# CNN ARCHITECTURE
# -------------------------

class FinalCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.flatten(x)
        x = self.fc(x)

        return x

# -------------------------
# LOAD MODEL
# -------------------------

@st.cache_resource
def load_model():

    model = FinalCNN().to(device)

    model.load_state_dict(
        torch.load(
            "mnist_cnn.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model

model = load_model()

# -------------------------
# IMAGE PREPROCESSING
# -------------------------

def preprocess_image(image):

    image = image.convert("L")

    corners = [
        image.getpixel((0, 0)),
        image.getpixel((image.width - 1, 0)),
        image.getpixel((0, image.height - 1)),
        image.getpixel((image.width - 1, image.height - 1))
    ]

    if sum(corners) / len(corners) > 127:
        image = ImageOps.invert(image)

    threshold_image = image.point(
        lambda p: 255 if p > 30 else 0
    )

    bbox = threshold_image.getbbox()

    if bbox is None:
        return None

    digit = image.crop(bbox)

    digit.thumbnail((20, 20))

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2

    canvas.paste(digit, (x, y))

    transform = transforms.ToTensor()

    image_tensor = transform(canvas).unsqueeze(0)

    return image_tensor.to(device)

# -------------------------
# CUSTOM STYLING
# -------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #FFFFFF;
}

.subtitle {
    text-align: center;
    color: #A0A0A0;
    font-size: 16px;
}

.result {
    background-color: #162B25;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}

.prediction {
    font-size: 65px;
    font-weight: bold;
    color: #4ADE80;
}

</style>
""", unsafe_allow_html=True)

# -------------------------
# HEADER
# -------------------------

st.markdown(
    '<div class="title">🔢 DigitLens</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Handwritten Digit Recognition Powered by Deep Learning</div>',
    unsafe_allow_html=True
)

st.write("")

st.divider()

# -------------------------
# UPLOAD SECTION
# -------------------------

st.subheader("Upload an image")

st.write(
    "Upload a handwritten digit from 0 to 9. "
    "Our CNN will analyse the image and predict the digit."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    input_tensor = preprocess_image(image)

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Original Image",
            use_container_width=True
        )

    if input_tensor is None:

        st.error("No digit detected. Please upload another image.")

    else:

        with col2:
            st.image(
                input_tensor.squeeze().cpu().numpy(),
                caption="Processed MNIST Image",
                clamp=True,
                use_container_width=True
            )

        if st.button("✨ Recognise Digit", use_container_width=True):

            with torch.no_grad():

                outputs = model(input_tensor)

                probabilities = torch.softmax(
                    outputs, dim=1
                )[0]

                predicted_digit = probabilities.argmax().item()

                confidence = probabilities[predicted_digit].item() * 100

            # Prediction result

            st.markdown(
                f"""
                <div class="result">
                    <p style="color:#A0A0A0;font-size:18px;">
                        Predicted Digit
                    </p>
                    <div class="prediction">
                        {predicted_digit}
                    </div>
                    <p style="color:#4ADE80;font-size:20px;">
                        Confidence: {confidence:.2f}%
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Confidence chart

            st.write("")

            st.subheader("Prediction Confidence")

            chart_data = pd.DataFrame({
                "Digit": [str(i) for i in range(10)],
                "Confidence": [
                    probabilities[i].item() * 100
                    for i in range(10)
                ]
            })

            st.bar_chart(
                chart_data,
                x="Digit",
                y="Confidence"
            )

            st.caption(
                "Confidence scores represent the model's "
                "predicted class probabilities."
            )

st.divider()

st.caption(
    "DigitLens | Built with PyTorch and Streamlit"
)
