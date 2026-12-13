# PlantCare AI: Plant Disease Detection Using Deep Learning
CSE-466 Python-Based Project, East Delta University
## About
Upload a plant leaf image and get the predicted plant, disease name, confidence score, causes, solution and prevention. Trained on the PlantVillage dataset (38 classes, 14 crops). Four models were compared: Custom CNN, MobileNetV2, ResNet50 and EfficientNetB0. The best model (ResNet50) is used in the web app.
## Training Notebook (code and results)
https://www.kaggle.com/code/trishadasgupta2026/notebook44
## Trained Model (best_model.keras)_(ResNet50)
[https://drive.google.com/file/d/1utNvfV-1nwMQKJ8LIb5JjfrZFRqU5rd5/view?usp=sharing]
## Run the app
pip install -r requirements.txt
streamlit run app.py
(best_model.keras and class_names.json must be in the same folder as app.py)
## Team
Nisha Das Gupta, Trisha Das Gupta, Madiha Shahrima, Nasima Akter Saima
