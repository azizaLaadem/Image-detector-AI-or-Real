# 🌍 AI vs. Real Image Detection System

With the rise of AI-generated content, it is becoming increasingly difficult to distinguish between reality and artificiality. This project addresses the urgent need for a reliable, automated system to identify images produced by AI, such as deepfakes.

---

## 🏗️ 1. Project Methodology
The project follows a rigorous machine learning development cycle to ensure a production-ready solution.

![Methodology](image_1d8d39.png)

* **Data Collection**: Gathering a diverse set of real and AI-generated samples.
* **Preprocessing**: Data cleaning and transformation.
* **Split of Data**: Dividing the dataset into Train, Validation, and Test sets.
* **Construction**: Architecture design and model training.
* **Evaluation**: Validation using specific metrics and performance analysis.
* **Deployment**: Final preparation for real-world usage.

---

## 📊 2. Dataset Distribution
The models were trained and validated on a massive dataset of **120,000 images**.

![Dataset](image_1d8d5d.png)

* **Total Images**: 120,000.
* **Training Set**: 100,000 images (50% Real / 50% Fake IA).
* **Test Set**: 20,000 images (50% Real / 50% Fake IA).

---

## 🛠️ 3. Preprocessing & Augmentation
To improve model robustness, the training pipeline includes various data augmentation techniques.

![Preprocessing](image_1d8d7f.png)

* **Train Generator**: Includes Rescale, Rotation ($15^\circ$), Shift, Flip, Zoom, and Shear.
* **Validation & Test**: Only normalization (Rescale) is applied to ensure an objective evaluation.

---

## 🤖 4. Model Architectures
Three distinct deep learning approaches were implemented and compared.

1.  **Classical CNN**: A custom architecture with 4 Convolutional blocks and Fully Connected layers.
2.  **ConvNeXt**: A modernized CNN inspired by Transformers, designed to be fast, stable, and high-performing.
3.  **Vision Transformer (ViT)**: A model that breaks images into patches and uses attention mechanisms to learn relationships between parts of the image.

---

## 📈 5. Comparative Analysis & Results
The models were evaluated across several performance metrics to identify the best solution for deployment.

![Analysis](image_1d90a5.png)

| Metric | Custom CNN | ConvNeXt-Tiny | Vision Transformer |
| :--- | :--- | :--- | :--- |
| **Test Accuracy** | 95.04% | 82.60% | **99.12%** |
| **Model Size** | **55.8 MB** | 420 MB | 1.3 GB |
| **Training Time**| **3h 03min**| 5h 46min | 12h 35min |

### **Performance Evolution**
Detailed confusion matrices and accuracy curves show that **ViT** offers the best performance, while the **Custom CNN** represents the ideal compromise for edge devices and production due to its speed and small size.

![Curves](image_1d90dd.png)

---

## 🚀 Installation & Usage

1. **Install Dependencies**:
   ```bash
   pip install tensorflow torch torchvision matplotlib pandas
# Load your preferred model and test an image
from detection_system import predict_image
result = predict_image("path/to/image.jpg", model="cnn_custom")
print(f"Result: {result}")
