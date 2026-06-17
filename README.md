# 📄 Resume Classification using Machine Learning

A Machine Learning project that automatically classifies resumes into different job categories using Natural Language Processing (NLP) and a K-Nearest Neighbors (KNN) classifier.

The project preprocesses resume text, converts it into numerical features using TF-IDF Vectorization, trains a machine learning model, and predicts the most relevant job category for unseen resumes.

---

## 🚀 Features

- Resume text cleaning and preprocessing
- TF-IDF feature extraction
- Multi-class resume classification
- Label encoding for job categories
- Trained using K-Nearest Neighbors (KNN)
- Model serialization using Pickle
- Predicts category for custom resume text

---

## 📂 Dataset

The project uses the **UpdatedResumeDataSet.csv** dataset.

Dataset structure:

| Column | Description |
|----------|-------------|
| Category | Resume category/job role |
| Resume | Resume text |

Example categories include:

- Data Science
- Python Developer
- Java Developer
- HR
- Advocate
- Sales
- Business Analyst
- Testing
- DevOps Engineer
- Mechanical Engineer
- Civil Engineer
- SAP Developer
- Web Designing
- and many more...

Total records: **962**

---

## 🛠 Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Regular Expressions (re)
- Pickle

---

## 📊 Workflow

### 1. Load Dataset

```python
df = pd.read_csv("UpdatedResumeDataSet.csv")
```

---

### 2. Exploratory Data Analysis

- Display dataset
- Check dimensions
- Plot category distribution

---

### 3. Resume Cleaning

The preprocessing removes:

- URLs
- Hashtags
- Mentions (@)
- Punctuation
- Non-ASCII characters
- Extra whitespaces

Example:

Before

```
Visit http://abc.com #AI @user Python!!!
```

After

```
Visit Python
```

---

### 4. Encode Categories

Uses LabelEncoder to convert text labels into numerical values.

Example:

```
Data Science → 6
HR → 12
Sales → 22
Python Developer → 20
```

---

### 5. TF-IDF Vectorization

Resume text is converted into numerical vectors using:

```python
TfidfVectorizer(stop_words="english", max_df=0.7)
```

---

### 6. Train-Test Split

```
80% Training
20% Testing
```

using

```python
train_test_split()
```

---

### 7. Model Training

The classifier used:

```python
KNeighborsClassifier()
```

---

### 8. Prediction

The trained model predicts the category of a new resume.

Example:

Input

```
python programming data analysis machine learning
```

Prediction

```
Data Science
```

---

## 📈 Model Performance

Achieved Accuracy:

```
97.41%
```

```
Accuracy Score = 0.9740932642487047
```

---

## 💾 Saved Models

The project saves the trained artifacts for future use.

```
tfidf.pkl
clf.pkl
label_encoder.pkl
```

These can be loaded later without retraining.


---



## 🔮 Future Improvements

- Replace KNN with SVM or XGBoost
- Use BERT embeddings for better accuracy
- Deploy using Flask or FastAPI
- Build a Streamlit web application
- Add PDF/DOCX resume upload support
- Improve preprocessing with lemmatization and stemming

---

## 👨‍💻 Author

**Vasu Mittal**

If you found this project helpful, consider giving it a ⭐ on GitHub.
