from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect 6 inputs
        features = [float(x) for x in request.form.values()]
        final_features = np.array(features).reshape(1, -1)
        
        # Scale and Predict
        scaled_features = scaler.transform(final_features)
        prediction = model.predict(scaled_features)[0]
        
        # Wine dataset targets are 0, 1, 2
        cultivars = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
        result = cultivars.get(prediction, "Unknown")
        
        return render_template('index.html', prediction_text=f'Predicted Origin: {result}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)