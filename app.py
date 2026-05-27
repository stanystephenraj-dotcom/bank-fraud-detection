from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load model
model = joblib.load('fraud_detection_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 🔴 DEBUG LINE (shows what input is coming)
        print("Form Data Received:", request.form)

        # Create 30 features
        features = [0] * 30

        # Get inputs
        time = float(request.form['time'])
        amount = float(request.form['amount'])

        # Map inputs
        features[0] = time
        features[29] = amount

        # Convert to model input
        input_data = np.array(features).reshape(1, -1)

        # Prediction
        prediction = model.predict(input_data)

        if prediction[0] == 0:
            result = "✅ Legitimate Transaction"
        else:
            result = "⚠️ Fraudulent Transaction"

        return render_template('index.html', prediction_text=result)

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)