# House Price Prediction

A machine learning project that predicts house prices using various property features and regression models.

## Project Overview

This project implements house price prediction using linear regression and ridge regression models. It includes data preprocessing, outlier detection and removal, feature engineering, and model evaluation.

## Features

- Data cleaning and preprocessing
- Outlier detection using IQR method
- Log transformation for skewed features
- Multiple regression models (Linear Regression, Ridge Regression)
- Model performance evaluation
- Data visualization with box plots

## Project Structure

```
house-price-prediction/
├── data.csv           # Dataset containing house features and prices
├── data_clean.py      # Data preprocessing and model training
├── predict.py         # House price prediction script
└── README.md          # Project documentation
```

## Dataset Features

The dataset includes the following features:
- `bedrooms` - Number of bedrooms
- `bathrooms` - Number of bathrooms  
- `sqft_living` - Living area square footage
- `sqft_lot` - Lot size square footage
- `floors` - Number of floors
- `waterfront` - Waterfront property (0/1)
- `view` - Property view rating
- `condition` - Property condition rating
- `yr_built` - Year built
- `yr_renovated` - Year renovated
- `price` - Target variable (house price)

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Usage

### Data Preprocessing and Training
```bash
python data_clean.py
```
This script:
- Loads and explores the dataset
- Applies log transformation to reduce skewness
- Removes outliers using statistical methods
- Trains Ridge and Linear Regression models
- Evaluates model performance

### Price Prediction
```bash
python predict.py
```
This script:
- Performs feature selection
- Trains Linear Regression model
- Makes predictions on test data
- Evaluates model with multiple random states

## Model Performance

The project implements two regression approaches:
1. **Ridge Regression** - With regularization to prevent overfitting
2. **Linear Regression** - Standard linear regression model

Both models use standardized features and log-transformed target variables for better performance.

## Data Preprocessing Steps

1. **Outlier Detection**: Uses IQR method to identify and handle outliers
2. **Log Transformation**: Applied to `sqft_lot`, `sqft_living`, and `price` to reduce skewness
3. **Feature Scaling**: StandardScaler applied to normalize feature values
4. **Feature Selection**: Removes irrelevant columns like date, location details

## Visualization

The project includes box plot visualizations to:
- Identify outliers in the original data
- Compare distributions before and after log transformation
- Visualize feature distributions across different variables

## Getting Started

1. Clone or download the project files
2. Install required dependencies
3. Ensure `data.csv` is in the project directory
4. Run the preprocessing script: `python data_clean.py`
5. Run predictions: `python predict.py`

## Results

The models provide R² scores indicating prediction accuracy. The Ridge regression model helps prevent overfitting while maintaining good predictive performance.