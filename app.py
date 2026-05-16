from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

model = joblib.load('vino_veritas_model.pkl')
scaler = joblib.load('scaler.pkl')

FEATURE_ORDER = [
    'fixed acidity', 'volatile acidity', 'citric acid',
    'residual sugar', 'chlorides', 'free sulfur dioxide',
    'total sulfur dioxide', 'density', 'pH',
    'sulphates', 'alcohol',
]

@app.route('/predict', methods=['POST'])
def predict():
    """Return a wine quality prediction for the given JSON input."""
    try:
        data = request.get_json()
        if not data:
            raise ValueError('JSON payload is required')

        feature_list = [data[name] for name in FEATURE_ORDER]
        features = np.array([feature_list], dtype=np.float64)
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]

        result = 'Good Quality' if prediction == 1 else 'Bad Quality'
        return jsonify({'quality_prediction': result})

    except KeyError as exc:
        return jsonify({'error': f'Missing required feature: {exc.args[0]}'}), 400
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception:
        return jsonify({'error': 'Unable to process request'}), 400

if __name__ == '__main__':
    app.run(port=5000, debug=True)