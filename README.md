 📧 Email Spam Classifier

A Machine Learning project that classifies email/SMS messages as **Spam** or **Ham (Not Spam)** using **Natural Language Processing (NLP)** and supervised learning algorithms.



## 🚀 Features

- Text preprocessing using NLP
- Spam/Ham classification
- Multiple ML algorithms comparison
- Real-time prediction support
- Model saving using Pickle
- Visualization of model performance

---

## 📁 Project Structure

```plaintext
EmailSpamClassifier/
│
├── dataset.csv              # Dataset file
├── train.py                 # Model training script
├── app.py                   # Prediction application
├── model.pkl                # Saved trained model
├── vectorizer.pkl           # TF-IDF vectorizer
├── requirements.txt         # Required dependencies
├── report.docx              # Project documentation
├── README.md                # Project description
│
└── screenshots/
    ├── confusion_matrix.png
    ├── accuracy_comparison.png
    └── spam_keywords.png
```

---

## 📊 Dataset

This project uses the **UCI SMS Spam Collection Dataset**.

Dataset columns:

| Column | Description |
|---------|-------------|
| v1 | Label (spam / ham) |
| v2 | Message content |

Download dataset:

https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

After downloading:

1. Rename file to `dataset.csv`
2. Place it inside the project folder

---

## 🛠 Technologies Used

- Python 3.8+
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Najinakrishnamoorthy/EmailSpamClassifier.git
```

Move into the project:

```bash
cd EmailSpamClassifier
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🧠 Model Training

Run:

```bash
python train.py
```

This process will:

- Load dataset
- Clean and preprocess text
- Train ML models
- Compare accuracy
- Save best model
- Generate charts

---

## ▶️ Run Application

```bash
python app.py
```

Example:

```plaintext
Input:
Congratulations! You won a free iPhone.

Output:
🚨 SPAM
```

```plaintext
Input:
Hey, are we meeting tomorrow?

Output:
✅ HAM
```

---

## 🤖 Algorithms Used

| Algorithm | Purpose |
|-----------|---------|
| Naive Bayes | Fast text classification |
| Logistic Regression | Probability-based prediction |
| SVM (LinearSVC) | High accuracy text classification |

---

## 📈 Results

The project compares model performance and generates:

- Confusion Matrix
- Accuracy Comparison
- Spam Keyword Analysis

Screenshots are stored in `/screenshots`.

---

📌 Future Improvements

- Deploy using Flask/Streamlit
- Add Email API integration
- Improve preprocessing
- Add Deep Learning models

---

## 👩‍💻 Author

Najina.K

Academic Machine Learning Project
