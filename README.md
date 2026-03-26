# Diabetes Prediction Web Application

A machine learning web application for diabetes prediction using Flask and scikit-learn.

## Features

- **Web Interface**: User-friendly form for inputting health metrics
- **Machine Learning**: Random Forest classifier trained on diabetes dataset
- **Real-time Prediction**: Instant risk assessment with confidence scores
- **Responsive Design**: Works on desktop and mobile devices
- **API Endpoint**: RESTful API for programmatic access
- **Modern UI**: Beautiful gradient design with smooth animations

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the web application:**
   ```bash
   python app.py
   ```

3. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

## Usage

### Web Interface
1. Fill in the health metrics form with:
   - Age
   - Sex (1=male, 2=female)
   - BMI (Body Mass Index)
   - Blood Pressure
   - Cholesterol levels (TC, LDL, HDL)
   - Triglycerides
   - Blood glucose measurements

2. Click "Predict Diabetes Risk" to get results

### API Usage
Send POST request to `/api/predict` with JSON data:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45.0,
    "sex": 1.0,
    "bmi": 25.5,
    "bp": 120.0,
    "s1": 180.0,
    "s2": 100.0,
    "s3": 50.0,
    "s4": 150.0,
    "s5": 95.0,
    "s6": 92.0
  }'
```

Response:
```json
{
  "prediction": 0,
  "probability": 0.85,
  "label": "No Diabetes"
}
```

## File Structure

```
my_project/
├── app.py                 # Flask web application
├── diabetes_prediction.py  # Original ML script
├── hello.py              # Simple hello script
├── requirements.txt       # Python dependencies
├── templates/            # HTML templates
│   ├── index.html       # Main form page
│   ├── result.html      # Results page
│   └── error.html       # Error page
├── model.pkl            # Trained model (auto-generated)
├── scaler.pkl           # Feature scaler (auto-generated)
└── README.md            # This file
```

## Model Details

- **Algorithm**: Random Forest Classifier
- **Dataset**: sklearn diabetes dataset (modified for binary classification)
- **Features**: 10 health indicators
- **Accuracy**: ~75-80% (varies with training)

## Health Indicators

1. **Age**: Patient's age in years
2. **Sex**: Biological sex (1=male, 2=female)
3. **BMI**: Body Mass Index in kg/m²
4. **BP**: Average blood pressure in mm Hg
5. **S1**: Total serum cholesterol (TC) in mg/dL
6. **S2**: Low-density lipoproteins (LDL) in mg/dL
7. **S3**: High-density lipoproteins (HDL) in mg/dL
8. **S4**: Triglycerides (TG) in mg/dL
9. **S5**: Blood glucose level in mg/dL
10. **S6**: Second blood glucose measurement in mg/dL

## Medical Disclaimer

⚠️ **This application is for educational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for any medical concerns.**

## Technologies Used

- **Backend**: Flask (Python web framework)
- **Machine Learning**: scikit-learn
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: pandas, numpy
- **Styling**: Custom CSS with gradients and animations

## Development

To run in development mode with debug features:
```bash
python app.py
```

The application will automatically train and save the model on first run, creating `model.pkl` and `scaler.pkl` files.
