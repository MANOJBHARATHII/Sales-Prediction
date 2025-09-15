# Sales Prediction

This repository contains a notebook for predicting sales using machine learning models. The workflow covers the full cycle from data cleaning and preprocessing to model building, evaluation, and feature importance analysis.

## Project Structure

- `sales_prediction.ipynb`: The main Jupyter notebook containing all code for data exploration, preprocessing, model training, evaluation, and predictions.
- `README.md`: Project overview and instructions.

## Data Preprocessing

- Handles missing values using KNN imputer and linear interpolation.
- Encodes categorical features using `OrdinalEncoder`.
- Feature engineering on columns such as `Item_Identifier`, `Item_Fat_Content`, and visibility.
- Drops less relevant features based on model importance analysis.

## Machine Learning Models

- **Random Forest Regressor**: Used for baseline and cross-validation.
- **Linear Regression**: Used for comparison.
- **XGBRFRegressor (XGBoost Random Forest)**: Used for final predictions and feature importance analysis. Shows best performance with mean R-squared ≈ 0.59.

## How to Use

1. **Install Dependencies**  
   The notebook uses the following Python libraries:
   - pandas
   - numpy
   - matplotlib
   - seaborn
   - scikit-learn
   - xgboost

   Install requirements with:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost
   ```

2. **Run the Notebook**  
   Open `sales_prediction.ipynb` in Jupyter or Google Colab and run the cells in order.

3. **Prediction Example**  
   After training, you can predict sales using:
   ```python
   # Example input: [Item_Weight, Item_MRP, Outlet_Identifier, Outlet_Establishment_Year, Outlet_Size, Outlet_Type, Item_visible_interpolate]
   sample_input = np.array([[10.0, 150.0, 9.0, 2000, 1.0, 1.0, 0.05]])
   pred = xg_final.predict(sample_input)[0]
   print("Predicted Item Outlet Sales:", pred)
   ```

## Results

- Best model: `XGBRFRegressor`  
- Mean Absolute Error: ~713  
- Most important features: `Outlet_Type`, `Outlet_Identifier`, `Item_MRP`, and `Outlet_Establishment_Year`.

## References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Original Colab Notebook](https://colab.research.google.com/github/Sivanesan-R/Sales-Prediction/blob/main/sales_prediction.ipynb)

## License

This project is licensed under the MIT License.
