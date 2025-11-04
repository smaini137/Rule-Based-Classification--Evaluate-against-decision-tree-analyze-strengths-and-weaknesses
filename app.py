from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files['dataset']
    if file and file.filename != '':
        df = pd.read_csv(file)
    else:
        from sklearn.datasets import load_iris
        data = load_iris()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target

    # --- Preprocess categorical columns ---
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype('category').cat.codes

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # --- Rule-Based Classifier ---
    rule_model = DecisionTreeClassifier(max_depth=2, random_state=42)
    rule_model.fit(X_train, y_train)
    rule_pred = rule_model.predict(X_test)
    rule_acc = accuracy_score(y_test, rule_pred)
    rules_text = export_text(rule_model, feature_names=list(X.columns))

    # --- Decision Tree Classifier ---
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)

    # --- Confusion Matrices ---
    plt.figure(figsize=(4,3))
    sns.heatmap(confusion_matrix(y_test, dt_pred), annot=True, fmt='d', cmap='Blues')
    plt.title("Decision Tree Confusion Matrix")
    plt.tight_layout()
    plt.savefig("static/dt_confusion.png")
    plt.close()

    plt.figure(figsize=(4,3))
    sns.heatmap(confusion_matrix(y_test, rule_pred), annot=True, fmt='d', cmap='Greens')
    plt.title("Rule-Based Confusion Matrix")
    plt.tight_layout()
    plt.savefig("static/rule_confusion.png")
    plt.close()

    # --- Accuracy Bar Chart ---
    plt.figure(figsize=(4,3))
    sns.barplot(x=['Rule-Based','Decision Tree'], y=[rule_acc*100, dt_acc*100], palette='Set2')
    plt.title('Accuracy Comparison')
    plt.ylabel('Accuracy (%)')
    plt.tight_layout()
    plt.savefig('static/accuracy_chart.png')
    plt.close()

    return render_template('result.html',
                           rule_acc=round(rule_acc*100,2),
                           dt_acc=round(dt_acc*100,2),
                           rules=rules_text)

if __name__ == '__main__':
    app.run(debug=True)
