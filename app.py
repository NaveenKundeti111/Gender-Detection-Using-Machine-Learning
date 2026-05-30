from flask import Flask, render_template, request, make_response
import pickle
import os

app = Flask(__name__)

@app.route('/favicon.ico')
def favicon():
    return make_response('', 204)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    message = ''
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        if not name:
            message = 'Please enter a name to predict.'
        elif os.path.exists('models/gender_model.pkl'):
            try:
                with open('models/gender_model.pkl', 'rb') as f:
                    model = pickle.load(f)
                result = model.predict([name])
                prediction = str(result[0]).strip() if result else None
                print(f"[DEBUG] Name: '{name}' -> Prediction: '{prediction}'")
            except Exception as e:
                message = f'Error loading model: {str(e)}'
                print(f"[ERROR] {message}")
        else:
            message = 'Model not found. Run src/train.py first to create models/gender_model.pkl.'
    return render_template('index.html', prediction=prediction, message=message)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
