# House Price Prediction API

A Machine Learning REST API built using **FastAPI** and **Scikit-learn** that predicts California house prices using a trained Random Forest Regression model.

The API supports individual predictions through JSON requests and bulk predictions through CSV file uploads.

## Project Structure

```text
House-Price-Prediction-API/
│
├── explore.py
├── train.py
├── main.py
├── house_features.joblib
├── README.md
└── .gitignore
```

The trained model file (`house_model.joblib`) is generated when you run `train.py`.

## Dataset

This project uses the **California Housing Dataset** provided by Scikit-learn.

The dataset contains information about California housing districts, including:

- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

The target variable is the median house value.

## Machine Learning Model

The project uses a **Random Forest Regressor** from Scikit-learn.

Model configuration:

- Algorithm: Random Forest Regression
- Number of Estimators: 100
- Training/Test Split: 80/20
- Random State: 42

Model evaluation uses:

- Mean Absolute Error (MAE)
- R² Score

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/NisitKakkad/House-Price-Prediction-API.git

cd House-Price-Prediction-API
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

### 3. Train the Model

```bash
python train.py
```

This generates the following model artifacts:

- `house_model.joblib`
- `house_features.joblib`

### 4. Start the API

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information and status |
| GET | `/health` | Model health information |
| POST | `/predict` | Predict an individual house price |
| POST | `/file-predict` | Generate predictions from an uploaded CSV file |



## Author

**Nisit Kakkad**

GitHub: [NisitKakkad](https://github.com/NisitKakkad)
