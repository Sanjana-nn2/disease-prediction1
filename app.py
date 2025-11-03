from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load saved model
model = joblib.load('saved_model/diabetes_model.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get input from form
    values = [float(x) for x in request.form.values()]
    final_input = np.array([values])
    prediction = model.predict(final_input)[0]
    result = "Diabetic" if prediction == 1 else "Not Diabetic"
    return render_template('index.html', prediction_text=f"Prediction: {result}")

if __name__ == '__main__':
    app.run(debug=True)
