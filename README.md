# NASA Climate Change Comments Analysis Project

A comprehensive machine learning project for NASA climate change social media comments analysis and engagement prediction using Python, Jupyter Notebook, and Flask.

## 🌍 Project Overview

This project provides an end-to-end machine learning pipeline for analyzing NASA climate change social media comments and predicting engagement metrics. It includes sentiment analysis, text processing, temporal pattern analysis, engagement prediction modeling, and web applications for interactive predictions.

### Key Features

- **Data Loading & Exploration**: Comprehensive analysis of NASA climate datasets
- **Data Preprocessing**: Missing value handling, feature scaling, and categorical encoding
- **Exploratory Data Analysis**: Statistical analysis, visualizations, and geographic mapping
- **Machine Learning Models**: Linear Regression, Random Forest, and XGBoost
- **Model Evaluation**: MAE, MSE, R² metrics with cross-validation
- **Future Projections**: Climate predictions using trained models
- **Web Application**: Flask-based interface for interactive predictions
- **Ethical Compliance**: Privacy-focused approach with no personal data

## 📁 Project Structure

```
climate_modeling_project/
├── data/                       # Dataset storage
│   └── (place your climate_nana.csv here)
├── notebooks/                  # Jupyter notebooks
│   └── climate_modeling_analysis.ipynb
├── models/                     # Trained models and results
│   ├── best_climate_model.pkl
│   ├── feature_scaler.pkl
│   ├── label_encoders.pkl
│   ├── model_metadata.json
│   ├── model_performance_comparison.csv
│   └── future_projections.csv
├── webapp/                     # Flask web application
│   ├── app.py
│   └── templates/
│       └── index.html
├── src/                       # Source code modules
├── docs/                      # Documentation
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Jupyter Notebook
- Your NASA climate dataset (CSV format)

### Installation

1. **Clone or download this project**
   ```bash
   cd /Users/nihal/climate_modeling_project
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv climate_env
   source climate_env/bin/activate  # On Windows: climate_env\Scripts\activate
   ```

3. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

4. **Place your dataset**
   - Copy your `climate_nana.csv` file to the `data/` directory
   - Update the `DATA_PATH` variable in the Jupyter notebook if needed

### Running the Analysis

1. **Start Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

2. **Open and run the main notebook**
   - Navigate to `notebooks/climate_modeling_analysis.ipynb`
   - Run all cells to perform the complete analysis
   - The notebook includes sample data generation if your dataset is not found

3. **View results**
   - Models and results will be saved to the `models/` directory
   - Visualizations and analysis will be displayed in the notebook

### Running the Web Application

After training the models using the Jupyter notebook:

1. **Navigate to the webapp directory**
   ```bash
   cd webapp
   ```

2. **Start the Flask application**
   ```bash
   python app.py
   ```

3. **Access the web interface**
   - Open your browser and go to `http://localhost:5000`
   - Enter climate parameters to get predictions
   - The app will use your trained model for predictions

## 📊 Data Requirements

The project expects a CSV file with the following columns (or similar):

- **Date**: Timestamp of the observation
- **CO2_Emissions**: CO2 concentration values (target variable)
- **Temperature_Anomaly**: Temperature deviation from normal
- **Latitude/Longitude**: Geographic coordinates
- **Region**: Geographic region (e.g., North America, Europe, Asia)
- **Station_Type**: Type of monitoring station (Urban, Rural, Ocean)

If your dataset has different column names, update the notebook accordingly.

## 🤖 Machine Learning Models

The project implements three baseline models:

1. **Linear Regression**
   - Simple linear relationship modeling
   - Feature scaling applied
   - Good baseline for comparison

2. **Random Forest Regressor**
   - Ensemble method with 100 trees
   - Handles non-linear relationships
   - Provides feature importance

3. **XGBoost Regressor**
   - Gradient boosting algorithm
   - Often achieves best performance
   - Robust to overfitting

### Model Selection

The best model is automatically selected based on test R² score and used for future projections and the web application.

## 📈 Evaluation Metrics

All models are evaluated using:

- **MAE (Mean Absolute Error)**: Average absolute prediction error
- **MSE (Mean Squared Error)**: Mean squared prediction error
- **R² Score**: Coefficient of determination (explained variance)
- **Cross-Validation**: 5-fold CV for robust performance estimation

## 🔮 Future Projections

The project generates climate projections for the next 10 years using:

- Historical pattern analysis
- Trend extrapolation
- Monte Carlo sampling for scenario generation
- Confidence intervals and uncertainty quantification

## 🌐 Web Application Features

The Flask web app provides:

- **Interactive Form**: Input climate parameters
- **Real-time Predictions**: Get predictions using the trained model
- **Model Information**: View model details and performance
- **Responsive Design**: Works on desktop and mobile devices
- **Error Handling**: Graceful error management
- **Privacy Compliance**: No personal data collection

## 🛡️ Ethical Considerations

This project follows ethical AI principles:

- **Data Privacy**: No personal information used or collected
- **Transparency**: All methods and code are documented
- **Reproducibility**: Random seeds set for consistent results
- **Uncertainty**: Cross-validation and confidence intervals provided
- **Limitations**: Clear documentation of model limitations

## 📋 API Endpoints (Flask App)

- `GET /`: Main web interface
- `POST /predict`: Make predictions (JSON API)
- `GET /model_info`: Get model metadata
- `GET /health`: Health check endpoint

### Prediction API Example

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Year": 2024,
    "Month": 12,
    "Temperature_Anomaly": 0.8,
    "Latitude": 40.7,
    "Longitude": -74.0,
    "Region": "North America",
    "Station_Type": "Urban"
  }'
```

## 🔧 Troubleshooting

### Common Issues

1. **Module not found errors**
   - Ensure all packages from `requirements.txt` are installed
   - Check your virtual environment is activated

2. **Dataset not found**
   - Verify your CSV file is in the `data/` directory
   - Update the `DATA_PATH` variable in the notebook

3. **Model not loading in web app**
   - Run the Jupyter notebook first to train and save models
   - Check that model files exist in the `models/` directory

4. **Permission errors**
   - Ensure you have write permissions for the project directory
   - Run with appropriate user permissions

### Performance Optimization

- For large datasets, consider data sampling in the notebook
- Reduce the number of estimators in Random Forest/XGBoost for faster training
- Use smaller batch sizes for predictions

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational and research purposes. Please ensure you have appropriate permissions for any datasets used.

## 🔗 Additional Resources

- [NASA Climate Data](https://climate.nasa.gov/evidence/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Plotly Documentation](https://plotly.com/python/)

## 📞 Support

If you encounter issues:

1. Check this README for troubleshooting steps
2. Review the Jupyter notebook comments and documentation
3. Check the Flask app logs for web application issues
4. Ensure all dependencies are correctly installed

---

**Note**: This project processes aggregated climate data without personal information to ensure privacy and ethical compliance. All predictions should be validated against domain expert knowledge and used responsibly for climate research and education purposes.
