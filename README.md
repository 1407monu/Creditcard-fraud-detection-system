💳 Credit Card Fraud Detection using Machine Learning
📌 Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques. Due to the highly imbalanced nature of fraud datasets, special techniques like SMOTE and undersampling are applied to improve model performance.

The project compares multiple models and evaluates them using advanced metrics to ensure accurate fraud detection.

🎯 Objectives
Detect fraudulent transactions effectively
Handle class imbalance using resampling techniques
Compare model performance
Minimize false negatives (missed fraud cases)
🧠 Models Used
Logistic Regression
Random Forest
⚖️ Imbalance Handling Techniques
Undersampling – Reduces majority class samples
SMOTE (Synthetic Minority Oversampling Technique) – Generates synthetic fraud samples
📊 Evaluation Metrics

Instead of relying only on accuracy, the project uses:

Precision – Correct fraud predictions
Recall – Ability to detect actual frauds
F1 Score – Balance between precision & recall
ROC-AUC Score – Overall model performance
📈 Visualizations

The project includes 3 key graphs:

Class Imbalance Distribution
ROC Curve Comparison
F1 Score Comparison
⚠️ Key Insights
Fraud datasets are highly imbalanced
SMOTE improves model performance compared to undersampling
Random Forest performs better than Logistic Regression
Recall is more important than accuracy in fraud detection
Reducing false negatives is critical
🛠️ Technologies Used
Python
Pandas, NumPy
Matplotlib, Seaborn
Scikit-learn
Imbalanced-learn
📂 Dataset
Credit Card Fraud Detection Dataset (Kaggle)

Download here:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

▶️ How to Run
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn

# Run the project
python main.py
📌 Project Structure
credit-card-fraud-detection/
│── main.py
│── creditcard.csv
│── README.md
🚀 Future Improvements
Add deep learning models
Deploy using Streamlit web app
Real-time fraud detection system
Feature importance analysis
👩‍💻 Author

Your Name

⭐ If you like this project

Give it a ⭐ on GitHub!
