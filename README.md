# AI-Based Student Dropout Prediction + Facial Recognition Attendance System

A comprehensive system that combines machine learning-based dropout prediction with facial recognition for automated attendance tracking.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Workflow](#workflow)
- [Dataset Generation](#dataset-generation)
- [EDA (Exploratory Data Analysis)](#eda-exploratory-data-analysis)
- [Model Training (Google Colab)](#model-training-google-colab)
- [Running the Application](#running-the-application)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## 🎯 Overview

This system predicts student dropout risk using machine learning models (XGBoost/RandomForest) trained on student data including:
- Attendance percentage
- Academic scores
- Indiscipline counts
- Online engagement scores

Additionally, it uses facial recognition technology to automatically track student attendance through webcam scanning.

## ✨ Features

### Machine Learning
- **Dropout Prediction**: Predicts student dropout probability using trained ML models
- **Feature Importance Analysis**: Identifies key factors contributing to dropout risk
- **Risk Level Classification**: Categorizes students into Low/Medium/High/Very High risk levels

### Facial Recognition
- **Real-time Face Detection**: Identifies students using webcam
- **Automatic Attendance Marking**: Marks attendance when face is recognized
- **Duplicate Prevention**: Prevents marking attendance twice on the same day

### Data Management
- **SQLite Database**: Stores student information and attendance records
- **Synthetic Dataset Generation**: Creates realistic training datasets
- **Comprehensive EDA**: Analyzes data with visualizations and reports

## 📁 Project Structure

```
project/
│── data/
│   └── dataset.csv                    # Generated synthetic dataset
│── eda/
│   ├── plots/                         # EDA visualization plots
│   └── eda_report.md                 # EDA analysis report
│── faces/                             # Face encodings storage
│   └── user_XXX/
│       ├── encoding.npy               # Face encoding
│       └── meta.json                  # User metadata
│── models/
│   └── dropout_model.pkl             # Trained ML model (from Colab)
│── app/
│   ├── main.py                       # Main application
│   ├── face_recognition_module.py    # Face recognition logic
│   ├── attendance_manager.py         # Attendance tracking
│   ├── prediction_module.py         # Dropout prediction
│   └── user_registration.py         # New user registration
│── database/
│   └── students.db                   # SQLite database
│── utils/
│   ├── preprocessing.py              # Data preprocessing pipeline
│   └── feature_importance_plot.py   # Feature visualization
│── colab/
│   └── train.ipynb                   # Google Colab training notebook
│── data_generator.py                 # Dataset generation script
│── requirements.txt                  # Python dependencies
│── README.md                         # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- Webcam (for facial recognition)
- Google Colab account (for model training)

### Step 1: Clone/Download the Project

```bash
# If using git
git clone <repository-url>
cd AI_Project

# Or download and extract the project folder
```

### Step 2: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### Step 3: Install dlib (if needed)

dlib can be tricky to install. If you encounter issues:

**Windows:**
```bash
pip install dlib
# If that fails, download pre-built wheel from:
# https://github.com/z-mahmud22/D Lib_Windows_Python3.x
```

**Linux:**
```bash
sudo apt-get install cmake
pip install dlib
```

**Mac:**
```bash
brew install cmake
pip install dlib
```

### Step 4: Initialize Database

```bash
python database/init_db.py
```

## 📊 Usage

### 1. Generate Synthetic Dataset

```bash
python data_generator.py
```

This creates `data/dataset.csv` with 5,000 synthetic student records.

**Output:**
- `data/dataset.csv` - Dataset file

### 2. Run Exploratory Data Analysis (EDA)

```bash
python eda/run_eda.py
```

This generates:
- Univariate analysis plots
- Bivariate analysis plots
- Correlation heatmap
- Class balance analysis
- Comprehensive EDA report

**Outputs:**
- `eda/plots/*.png` - All visualization plots
- `eda/eda_report.md` - Detailed analysis report

### 3. Preprocess Dataset (Optional)

```bash
python utils/preprocessing.py
```

This creates a preprocessing pipeline and saves it for later use.

**Output:**
- `models/preprocessor.pkl` - Saved preprocessing pipeline

### 4. Train Model in Google Colab

#### Step 4.1: Upload Dataset to Google Drive

1. Upload `data/dataset.csv` to your Google Drive
2. Place it in: `MyDrive/AI_Project/data/dataset.csv`

#### Step 4.2: Open Colab Notebook

1. Open Google Colab: https://colab.research.google.com/
2. Upload `colab/train.ipynb` or create a new notebook
3. Copy the contents from `colab/train.ipynb`

#### Step 4.3: Run Training

1. Mount Google Drive in the notebook
2. Update the dataset path if needed
3. Run all cells sequentially
4. The notebook will:
   - Load and preprocess data
   - Train XGBoost and RandomForest models
   - Evaluate performance
   - Generate visualizations
   - Save model to Google Drive

**Outputs (saved to Google Drive):**
- `MyDrive/AI_Project/models/dropout_model.pkl` - Trained model
- `MyDrive/AI_Project/models/scaler.pkl` - Feature scaler
- `MyDrive/AI_Project/models/model_comparison.png` - Model comparison
- `MyDrive/AI_Project/models/confusion_matrices.png` - Confusion matrices
- `MyDrive/AI_Project/models/roc_curve.png` - ROC curve
- `MyDrive/AI_Project/models/feature_importance.png` - Feature importance

#### Step 4.4: Download Model to Local Machine

1. Go to Google Drive
2. Navigate to `MyDrive/AI_Project/models/`
3. Download `dropout_model.pkl` and `scaler.pkl`
4. Place them in your local `project/models/` folder

### 5. Run the Main Application

```bash
python app/main.py
```

This launches the GUI application with the following features:

#### Features:

1. **🔍 Scan Face & Identify**
   - Opens webcam
   - Recognizes registered students
   - Displays student name

2. **📝 Mark Attendance**
   - Marks attendance for recognized student
   - Prevents duplicate attendance (same day)
   - Updates attendance statistics

3. **🔮 Check Dropout Prediction**
   - Shows dropout probability
   - Displays risk level
   - Shows contributing factors
   - Provides recommendations

4. **➕ Register New Student**
   - Collects student information
   - Captures face (20-30 frames)
   - Saves face encoding
   - Inserts into database
   - Runs initial prediction

5. **📊 View All Students**
   - Lists all registered students
   - Shows attendance statistics
   - Displays last attendance date

6. **🔄 Refresh Face Database**
   - Reloads all face encodings
   - Updates known faces list

## 🔄 Workflow

### Complete Workflow:

```
1. Generate Dataset (Local)
   └─> data/dataset.csv

2. Run EDA (Local)
   └─> eda/plots/*.png, eda/eda_report.md

3. Train Model (Google Colab)
   ├─> Upload dataset.csv to Google Drive
   ├─> Run colab/train.ipynb
   └─> Download dropout_model.pkl to local models/

4. Run Application (Local)
   ├─> Register students (face capture)
   ├─> Mark attendance (face recognition)
   └─> Check predictions (ML model)
```

## 📈 Dataset Generation

The `data_generator.py` script creates realistic synthetic data with:

- **Features:**
  - `attendance_percentage` (0-100)
  - `academic_score` (0-10)
  - `indiscipline_count` (0-10)
  - `online_engagement_score` (0-100)
  - `dropout` (0/1) - Target variable

- **Correlations:**
  - Low attendance → Higher dropout
  - Low academic score → Higher dropout
  - High indiscipline → Higher dropout
  - Low engagement → Higher dropout

- **Noise:** Added to avoid perfect linearity

## 📊 EDA (Exploratory Data Analysis)

The EDA script (`eda/run_eda.py`) performs:

1. **Univariate Analysis:**
   - Histograms
   - KDE plots
   - Box plots
   - Outlier detection (IQR method)

2. **Bivariate Analysis:**
   - Feature vs dropout relationships
   - Distribution comparisons

3. **Correlation Analysis:**
   - Correlation matrix
   - Heatmap visualization

4. **Class Balance:**
   - Distribution analysis
   - SMOTE recommendations

## 🤖 Model Training (Google Colab)

The Colab notebook (`colab/train.ipynb`) includes:

1. **Data Loading & Preprocessing:**
   - Missing value handling
   - Feature scaling (StandardScaler)
   - SMOTE for class imbalance
   - Train-test split

2. **Model Training:**
   - XGBoost Classifier
   - RandomForest Classifier
   - Hyperparameter tuning

3. **Evaluation:**
   - Accuracy
   - F1-Score
   - Confusion Matrix
   - ROC-AUC Curve
   - Feature Importance

4. **Model Saving:**
   - Saves best model to Google Drive
   - Saves scaler for preprocessing

## 🖥️ Running the Application

### Main Application (`app/main.py`)

The main application provides a GUI interface for:

- **Face Recognition:** Real-time student identification
- **Attendance Management:** Automatic attendance tracking
- **Dropout Prediction:** Risk assessment and recommendations
- **Student Registration:** New student onboarding

### Command Line Tools

**Register a new student:**
```bash
python app/user_registration.py
```

**Test attendance manager:**
```bash
python app/attendance_manager.py
```

**Test prediction module:**
```bash
python app/prediction_module.py
```

## 🔧 Troubleshooting

### Common Issues:

1. **"Model file not found"**
   - Solution: Train model in Colab and download `dropout_model.pkl` to `models/`

2. **"Camera not found"**
   - Solution: Check webcam connection and permissions
   - Try different camera index: Change `camera_index=0` to `camera_index=1`

3. **"dlib installation failed"**
   - Solution: Install cmake first, then dlib
   - Or use pre-built wheels for your platform

4. **"Face not recognized"**
   - Solution: Ensure good lighting
   - Make sure face is clearly visible
   - Re-register with better quality frames

5. **"Database locked"**
   - Solution: Close other connections to the database
   - Restart the application

### Performance Tips:

- Use GPU in Colab for faster model training
- Reduce number of frames for faster face capture (minimum 15-20)
- Close unnecessary applications when running face recognition

## 📝 Notes

- **Face Recognition Threshold:** Default is 0.6 (lower = more strict)
- **Model Performance:** XGBoost typically performs better than RandomForest
- **Database:** SQLite database is created automatically if missing
- **Logging:** All modules include comprehensive logging

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

AI Project - Student Dropout Prediction System

## 🙏 Acknowledgments

- face_recognition library by Adam Geitgey
- scikit-learn for ML algorithms
- XGBoost for gradient boosting
- OpenCV for computer vision

---

**🎉 Happy Coding!**

For questions or issues, please check the troubleshooting section or open an issue.


