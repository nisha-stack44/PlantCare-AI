# PlantCare AI: Plant Disease Detection Using Deep Learning
CSE-466 Python-Based Project, East Delta University
## About
Plant diseases can reduce crop yield and quality, and many farmers cannot identify them early because they lack access to experts. PlantCare AI is a deep learning based web application that detects plant diseases from a single leaf photo, so farmers, gardeners, students and home plant owners can get quick and easy guidance.

### What the app does
The user uploads a clear photo of a plant leaf. The app then shows:
- the predicted plant name and disease name
- a prediction confidence score
- a description of the disease and its symptoms
- possible causes
- suggested solutions and prevention tips

The user does not need to choose any model. The best performing model is used automatically.

### Dataset
The models were trained on the PlantVillage dataset (about 54,000 images of healthy and diseased leaves), covering 38 classes across 14 crops. Images were resized to 224 x 224, pixel values were normalised, and the data was split into 70% training, 15% validation and 15% testing. The same split was used for all models, and data augmentation was applied to the training set only.

### Models
Four deep learning models were trained and compared:
1. Custom CNN (baseline, trained from scratch)
2. MobileNetV2 (transfer learning)
3. ResNet50 (transfer learning)
4. EfficientNetB0 (transfer learning)

They were evaluated using accuracy, precision, recall, F1-score and confusion matrix. ResNet50 was selected as the best model and is used in the web app. Detailed results are available in the training notebook linked below.

### Web application
The app is built with Streamlit. It supports English and Bangla (বাংলা), and includes a farmer's corner with tips such as signs to watch for, quick care habits and when to ask an expert. It also shows the Agriculture Call Centre number (16123) for users who want to talk to a person.

### Limitations
The model was trained on PlantVillage images (single leaf, plain background), so accuracy may be lower on real-field photos with complex backgrounds. For best results, use one leaf per photo, good natural light and a close, focused shot. The predictions are general guidance only. For serious cases, please consult a local agriculture expert.
## Training Notebook (code and results)
https://www.kaggle.com/code/trishadasgupta2026/notebook44
## Trained Model (best_model.keras)_(ResNet50)[https://drive.google.com/file/d/1utNvfV-1nwMQKJ8LIb5JjfrZFRqU5rd5/view?usp=sharing
## Run the app

### Requirements
- Python 3.x (write the version you used, check with `python --version`)
- Packages: streamlit, tensorflow, pillow, numpy (listed in `requirements.txt`)

### Folder structure
Download `best_model.keras` from the Google Drive link above and keep all files in one folder:

```
PlantCare-AI/
├── app.py
├── best_model.keras
├── class_names.json
├── disease_info.json
└── requirements.txt
```

### Steps
1. Download or clone this repository.
2. Download `best_model.keras` (Google Drive link above) and put it in the same folder as `app.py`.
3. Open a terminal in that folder and install the packages:

```
pip install -r requirements.txt
```

4. Start the app:

```
streamlit run app.py
```

5. The app opens in your browser at `http://localhost:8501`.
6. Upload a clear leaf image (JPG or PNG) and read the prediction, causes, solution and prevention.

### Troubleshooting
- **Model file not found:** make sure `best_model.keras` and `class_names.json` are in the same folder as `app.py`.
- **TensorFlow install fails:** use a Python version supported by TensorFlow and install in a fresh virtual environment.
- **Low confidence warning:** upload a closer, well-lit photo of a single leaf.
## Team
Nisha Das Gupta, Trisha Das Gupta, Madiha Shahrima, Nasima Akter Saima
