# House Price Prediction using Linear Regression

## Overview
This project predicts house prices using the Linear Regression algorithm. The model is trained on a housing dataset containing features such as area, bedrooms, bathrooms, stories, and parking spaces.

## Features
- Load housing dataset using Pandas
- Data preprocessing
- Train a Linear Regression model
- Predict house prices
- Evaluate model performance using:
  - Mean Absolute Error (MAE)
  - Mean Squared Error (MSE)
  - R² Score
- Visualize Actual vs Predicted House Prices

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Dataset
The dataset includes:
- Price
- Area
- Bedrooms
- Bathrooms
- Stories
- Parking

## Project Structure

```
House-Price-Prediction/
│
├── housing.csv
├── house_price_prediction.py
├── prediction_plot.png
├── README.md
├── report/
└── screenshots/
```

## How to Run

Install the required libraries:

```bash
pip install pandas matplotlib scikit-learn
```

Run the program:

```bash
python house_price_prediction.py
```

## Output
- Trained Linear Regression model
- Predicted house prices
- Model evaluation metrics
- Scatter plot comparing Actual vs Predicted Prices

## Author

Jyoti Kumari