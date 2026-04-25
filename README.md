# Student Placement Prediction System using Logistic Regression

## Overview
This project presents a machine learning-based system for predicting student placement outcomes using Logistic Regression. The model analyzes academic performance and skill-based attributes to determine the likelihood of a student being placed.

The system also includes performance evaluation metrics, graphical visualizations, and an interactive terminal interface for real-time predictions.

---

## Objective
To develop a predictive model that estimates student placement status based on key features such as:
- CGPA
- Internships
- Projects
- Aptitude Score
- Communication Skills
- Technical Skills

---

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Rich (for enhanced terminal interface)

---

## Machine Learning Model
- Primary Algorithm: Logistic Regression
- Secondary Model: Random Forest (for comparison)

### Techniques Applied
- Data preprocessing
- Feature scaling using StandardScaler
- Train-test split
- Cross-validation
- Model evaluation using standard metrics

---

## Features
- Predicts placement status based on user input
- Displays model evaluation metrics:
  - Accuracy Score
  - Confusion Matrix
  - Classification Report
- Provides graphical analysis:
  - Model accuracy comparison
  - Confusion matrix visualization
  - Feature importance analysis
  - ROC curve
- Interactive terminal-based user interface

---

## Dataset
The dataset consists of structured student data including academic and skill-related features.

**File:** `placement_data.csv`

---

## How to Run

### 1. Install Required Libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn rich
```

### 2. Run the Program
```bash
python placement_prediction.py
```

---

## Results
The model demonstrates good performance in predicting student placement outcomes based on academic and skill-based features. Evaluation metrics such as accuracy, confusion matrix, and classification report indicate that the model can effectively identify placement patterns.

Graphical visualizations including accuracy comparison, confusion matrix heatmap, feature importance, and ROC curve help in understanding model behavior and performance.

---
## Screenshots

### Model Output
![Output](output1.png)

### Additional Output
![Output](output2.png)

### Accuracy Graph
![Accuracy](graph-1.png)

### Additional Graph
![Graph](graph-2.png)

### Confusion Matrix
![Confusion Matrix](cm-1.png)

### Feature Importance / Plot
![Plot](fig1.png)

---

## Future Enhancements
- Use larger and real-world datasets  
- Add more features such as certifications and coding skills  
- Implement advanced algorithms (SVM, Gradient Boosting, Neural Networks)  
- Deploy as a web application using Streamlit or Flask  
- Improve prediction using probability-based decision making  

---

## Conclusion
This project highlights the application of machine learning in predicting student placement outcomes. It provides a practical and effective approach for analyzing student data and generating meaningful predictions.

---

## Author
V. Srinikhil
