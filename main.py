from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model & columns
model = joblib.load('bike_price_model.pkl')
model_cols = joblib.load('bike_model_columns.pkl')

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    # Create dataframe from form input
    sample = pd.DataFrame([{
        'bike_name': data['bike_name'],
        'city': data['city'],
        'kms_driven': data['kms_driven'],
        'owner': data['owner'],
        'age': data['age'],
        'power': data['power'],
        'brand': data['brand']
    }])

    # Encode & align columns
    sample = pd.get_dummies(sample)
    sample = sample.reindex(columns=model_cols, fill_value=0)

    # Predict
    price = model.predict(sample)[0]

    return jsonify({
        'predicted_price': round(float(price), 0)
    })

# if __name__ == '__main__':
#     app.run(debug=True)

import os

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
