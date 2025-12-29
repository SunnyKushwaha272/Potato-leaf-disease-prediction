# 🥔 Potato Disease Prediction using CNN

This project is a **deep learning–based web application** that predicts diseases in potato leaf images using a **Convolutional Neural Network (CNN)**.  
The model classifies images into three categories:

- Early Blight  
- Late Blight  
- Healthy  

The application is built using **TensorFlow**, **Keras**, and **Streamlit**, and is designed for **educational and research purposes**.

---

## 📸 Application Screenshots

### Home Page
![Home Page](image/img1.png)

### Prediction Result
![Prediction Result](image/img2.png)


### Prediction Result
![Prediction Result](image/img3.png)

> Screenshots are stored inside the `images/` directory and referenced using relative paths.

---

## 🧠 Model Overview

- Architecture: Convolutional Neural Network (CNN)
- Input Image Size: **256 × 256**
- Output Layer: **Softmax (3 classes)**
- Loss Function: **Sparse Categorical Crossentropy**
- Optimizer: **Adam**

The model was trained on the **PlantVillage dataset**, which contains labeled images of healthy and diseased plant leaves.

---

## 📊 Dataset

- Dataset Name: **PlantVillage**
- Number of Classes: **3**
- Classes:
  - Early Blight
  - Late Blight
  - Healthy
- Images are resized and normalized using preprocessing layers within the model.

---

## ⚙️ How the Application Works

1. User uploads a potato leaf image  
2. Image is resized to 256×256  
3. CNN extracts visual features  
4. Softmax layer outputs class probabilities  
5. Final prediction and confidence score are displayed  

---

## 🖥️ Technology Stack

- Python  
- TensorFlow / Keras  
- Streamlit  
- NumPy  
- Pillow  

## Dataset

This project uses the **PlantVillage Dataset** for training and evaluation.

- Source: Kaggle
- Link: https://www.kaggle.com/datasets/emmarex/plantdisease

The dataset is not included in this repository due to size constraints.

