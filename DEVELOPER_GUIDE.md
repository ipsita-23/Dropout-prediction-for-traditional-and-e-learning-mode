# Developer Guide - Step-by-Step Instructions

This guide will walk you through setting up and running the complete Student Dropout Prediction System.

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Initial Setup](#initial-setup)
3. [Dataset Generation](#dataset-generation)
4. [Exploratory Data Analysis (Optional)](#exploratory-data-analysis-optional)
5. [Model Training in Google Colab](#model-training-in-google-colab)
6. [Download Trained Model](#download-trained-model)
7. [Run the Application](#run-the-application)
8. [Using the System](#using-the-system)
9. [Troubleshooting](#troubleshooting)

---

## 1. Prerequisites

### Required Software
- **Python 3.8 or higher** - [Download here](https://www.python.org/downloads/)
- **Google Account** - For Google Colab (free)
- **Webcam** - For facial recognition features
- **Git** (optional) - For version control

### Python Packages
All packages will be installed automatically, but here's what you need:
- numpy, pandas, scikit-learn
- xgboost, imbalanced-learn
- matplotlib, seaborn
- opencv-python, face-recognition
- joblib, tkinter (usually pre-installed)

---

## 2. Initial Setup

### Step 2.1: Verify Project Structure

Check that you have all folders:
```
AI_Project/
├── data/
├── eda/
├── faces/
├── models/
├── app/
├── database/
├── utils/
└── colab/
```

### Step 2.2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### Step 2.3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

**Note:** If `face-recognition` or `dlib` installation fails:
- **Windows:** You may need to install Visual C++ Build Tools
- **Linux:** `sudo apt-get install cmake` then retry
- **Mac:** `brew install cmake` then retry

For now, you can skip `face-recognition` if it fails - the ML model training doesn't need it.

---

## 3. Dataset Generation

### ✅ Already Done!

The dataset has already been generated:
- **File:** `data/dataset.csv`
- **Records:** 5,000 student records
- **Status:** Ready to use

If you need to regenerate it:
```bash
python data_generator.py
```

**Output:**
- Creates `data/dataset.csv` with synthetic student data

---

## 4. Exploratory Data Analysis (Optional)

This step is optional but recommended to understand your data.

### Step 4.1: Run EDA Script

```bash
python eda/run_eda.py
```

**What it does:**
- Generates univariate analysis plots
- Creates bivariate analysis visualizations
- Produces correlation heatmaps
- Analyzes class balance
- Creates comprehensive EDA report

**Outputs:**
- `eda/plots/*.png` - All visualization plots
- `eda/eda_report.md` - Detailed analysis report

**Time:** ~2-3 minutes

---

## 5. Model Training in Google Colab

This is the **MOST IMPORTANT** step. You'll train the ML model using Google Colab's free GPU/CPU.

### Step 5.1: Upload Dataset to Google Drive

1. **Open Google Drive:** https://drive.google.com
2. **Create folder structure:**
   - Create folder: `AI_Project`
   - Inside it, create: `data` folder
   - Inside it, create: `models` folder
3. **Upload dataset:**
   - Upload `data/dataset.csv` to `MyDrive/AI_Project/data/dataset.csv`

**Alternative:** You can also upload directly in Colab (see notebook instructions)

### Step 5.2: Open Google Colab

1. **Go to:** https://colab.research.google.com
2. **Sign in** with your Google account
3. **Upload notebook:**
   - Click "Upload" tab
   - Select `colab/train.ipynb` from your project
   - Or create new notebook and copy code from `colab/train.ipynb`

### Step 5.3: Configure Runtime (Optional but Recommended)

1. **Click:** Runtime → Change runtime type
2. **Select:** 
   - Hardware accelerator: **GPU** (if available) or **CPU**
   - Runtime type: **Python 3**
3. **Click:** Save

**Note:** The notebook will automatically detect GPU/CPU, so this step is optional.

### Step 5.4: Run All Cells

1. **Mount Google Drive:**
   - Run the cell that mounts Google Drive
   - Authorize access when prompted
   - Click "Connect to Google Drive"

2. **Update Dataset Path (if needed):**
   - Check the path in the "Load Dataset" cell
   - Update if your Google Drive structure is different
   - Default: `/content/drive/MyDrive/AI_Project/data/dataset.csv`

3. **Run All Cells:**
   - Click: Runtime → Run all
   - Or run each cell sequentially (Shift+Enter)

**What happens:**
- ✅ Installs packages
- ✅ Detects GPU/CPU automatically
- ✅ Loads and preprocesses data
- ✅ Trains XGBoost model (uses GPU if available)
- ✅ Trains RandomForest model
- ✅ Evaluates both models
- ✅ Generates visualizations
- ✅ Saves model to Google Drive

**Time:** 
- With GPU: ~5-10 minutes
- With CPU: ~15-20 minutes

### Step 5.5: Verify Model Training

Check the outputs:
- ✅ Model performance metrics (Accuracy, F1-Score, ROC-AUC)
- ✅ Confusion matrices
- ✅ ROC curves
- ✅ Feature importance plots
- ✅ Model comparison charts

**Expected Performance:**
- Accuracy: >85%
- F1-Score: >0.80
- ROC-AUC: >0.90

---

## 6. Download Trained Model

### Step 6.1: Locate Model in Google Drive

1. **Open Google Drive:** https://drive.google.com
2. **Navigate to:** `MyDrive/AI_Project/models/`
3. **You should see:**
   - `dropout_model.pkl` - The trained model
   - `scaler.pkl` - Feature scaler
   - `model_comparison.png` - Comparison plot
   - `confusion_matrices.png` - Confusion matrices
   - `roc_curve.png` - ROC curve
   - `feature_importance.png` - Feature importance

### Step 6.2: Download Model Files

1. **Download `dropout_model.pkl`:**
   - Right-click → Download
   - Save to your local `models/` folder

2. **Download `scaler.pkl` (optional but recommended):**
   - Right-click → Download
   - Save to your local `models/` folder

3. **Verify files:**
   ```
   models/
   ├── dropout_model.pkl  ✅
   └── scaler.pkl         ✅ (optional)
   ```

### Step 6.3: Verify Model Location

Check that your local structure looks like:
```
AI_Project/
├── models/
│   ├── dropout_model.pkl  ← Must be here!
│   └── scaler.pkl         ← Optional but recommended
```

---

## 7. Run the Application

### Step 7.1: Initialize Database (If Not Done)

```bash
python database/init_db.py
```

**Output:** Creates `database/students.db` if it doesn't exist

### Step 7.2: Launch Main Application

```bash
python app/main.py
```

**What opens:**
- GUI window with buttons for all features
- Output panel showing system messages
- Status bar at the bottom

### Step 7.3: Verify Application Works

1. **Check GUI loads:** Window should open without errors
2. **Check model loads:** Should see "Ready" status (or warning if model not found)
3. **Test buttons:** All buttons should be clickable

---

## 8. Using the System

### 8.1: Register a New Student

1. **Click:** "➕ Register New Student"
2. **Enter information:**
   - Student name
   - Academic score (0-10)
   - Indiscipline count (0-10)
   - Online engagement score (0-100)
3. **Face capture:**
   - Look at webcam
   - System captures 20-30 frames
   - Press 'Q' to cancel if needed
4. **Result:**
   - Student registered in database
   - Face encoding saved
   - Initial dropout prediction made

### 8.2: Mark Attendance

1. **Click:** "🔍 Scan Face & Identify"
2. **Look at webcam:**
   - System recognizes your face
   - Shows your name and distance
   - Press 'Q' to quit camera
3. **Click:** "📝 Mark Attendance"
4. **Result:**
   - Attendance marked
   - Statistics updated
   - Prevents duplicate attendance (same day)

### 8.3: Check Dropout Prediction

1. **Identify student** (using "Scan Face & Identify")
2. **Click:** "🔮 Check Dropout Prediction"
3. **View results:**
   - Dropout probability
   - Risk level (Low/Medium/High/Very High)
   - Contributing factors
   - Recommendations

### 8.4: View All Students

1. **Click:** "📊 View All Students"
2. **See list:**
   - All registered students
   - Attendance statistics
   - Last attendance date

---

## 9. Troubleshooting

### Issue: "Model file not found"

**Solution:**
1. Make sure you trained the model in Colab
2. Download `dropout_model.pkl` from Google Drive
3. Place it in `models/dropout_model.pkl`
4. Restart application

### Issue: "Camera not found"

**Solution:**
1. Check webcam is connected
2. Check webcam permissions
3. Try different camera index in code (0, 1, 2...)
4. Close other applications using camera

### Issue: "Face not recognized"

**Solution:**
1. Ensure good lighting
2. Face should be clearly visible
3. Remove glasses/mask if possible
4. Re-register with better quality frames
5. Check face encoding files exist in `faces/` folder

### Issue: "dlib/face-recognition installation failed"

**Solution:**
- **Windows:** Install Visual C++ Build Tools
- **Linux:** `sudo apt-get install cmake build-essential`
- **Mac:** `brew install cmake`
- **Alternative:** Skip face recognition for now, ML model works without it

### Issue: "Database locked"

**Solution:**
1. Close other connections to database
2. Restart application
3. Check if another instance is running

### Issue: "GPU not available in Colab"

**Solution:**
- This is normal! The notebook will automatically use CPU
- Training will work, just slower
- You can try again later for GPU access
- Free Colab GPU has usage limits

### Issue: "Import errors"

**Solution:**
1. Make sure virtual environment is activated
2. Reinstall dependencies: `pip install -r requirements.txt`
3. Check Python version: `python --version` (should be 3.8+)

---

## 10. Quick Reference

### File Locations

| File | Location | Purpose |
|------|----------|---------|
| Dataset | `data/dataset.csv` | Training data |
| Model | `models/dropout_model.pkl` | Trained ML model |
| Database | `database/students.db` | Student records |
| Face encodings | `faces/user_XXX/` | Face data |
| Colab notebook | `colab/train.ipynb` | Training notebook |

### Key Commands

```bash
# Generate dataset
python data_generator.py

# Run EDA
python eda/run_eda.py

# Initialize database
python database/init_db.py

# Run application
python app/main.py

# Test modules individually
python app/prediction_module.py
python app/attendance_manager.py
```

### Expected File Sizes

- `dataset.csv`: ~200 KB
- `dropout_model.pkl`: ~500 KB - 2 MB
- `students.db`: Grows with usage
- Face encodings: ~1 KB each

---

## 11. Next Steps After Setup

### For Development:

1. **Customize Models:**
   - Edit `colab/train.ipynb` to tune hyperparameters
   - Experiment with different algorithms
   - Add more features

2. **Enhance UI:**
   - Modify `app/main.py` for custom features
   - Add new buttons/functions
   - Improve styling

3. **Add Features:**
   - Export attendance reports
   - Email notifications
   - Dashboard visualizations
   - Batch student import

### For Production:

1. **Deploy Database:**
   - Consider PostgreSQL for production
   - Add backup mechanisms
   - Implement user authentication

2. **Improve Security:**
   - Encrypt face encodings
   - Secure database connections
   - Add access controls

3. **Scale System:**
   - Use cloud storage for face encodings
   - Implement caching
   - Add API endpoints

---

## 12. Support & Resources

### Documentation Files:
- `README.md` - Complete project documentation
- `QUICKSTART.md` - Quick start guide
- `PROJECT_STATUS.md` - Current project status
- `DEVELOPER_GUIDE.md` - This file

### Getting Help:

1. **Check documentation** in README.md
2. **Review error messages** in application output
3. **Check logs** for detailed error information
4. **Verify file locations** match expected structure

### Common Workflow:

```
1. Setup environment → 2. Generate data → 3. Train model (Colab) 
→ 4. Download model → 5. Run application → 6. Register students 
→ 7. Mark attendance → 8. Check predictions
```

---

## ✅ Checklist

Use this checklist to track your progress:

### Setup Phase
- [ ] Python 3.8+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] Database initialized
- [ ] Dataset generated

### Training Phase
- [ ] Dataset uploaded to Google Drive
- [ ] Colab notebook opened
- [ ] All cells executed successfully
- [ ] Model trained and evaluated
- [ ] Model downloaded to local machine

### Application Phase
- [ ] Model file in `models/` folder
- [ ] Application launches successfully
- [ ] Test student registration
- [ ] Test face recognition
- [ ] Test attendance marking
- [ ] Test dropout prediction

---

**🎉 You're all set! The system is ready to use!**

If you encounter any issues, refer to the Troubleshooting section or check the error messages for specific guidance.

