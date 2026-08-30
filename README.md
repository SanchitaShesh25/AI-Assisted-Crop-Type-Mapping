# AI-Assisted Crop Type Mapping Using Multi-Seasonal Satellite Data

This project uses Sentinel-2 satellite images and machine learning to identify and map different crop types.

The project focuses on crop mapping for Kharif, Rabi and Zaid seasons for the years 2022–2024. NDVI and other satellite features are used for analysis, and an XGBoost model is used for crop classification.

## Tools & Technologies

- Python
- XGBoost
- Scikit-learn
- Pandas & NumPy
- Matplotlib
- GIS / Remote Sensing
- Sentinel-2 Satellite Data

## What this project includes

- Crop maps for 2022, 2023 and 2024
- NDVI maps and time-series analysis
- Crop area statistics
- Cropping pattern analysis
- Confusion matrix
- Feature importance
- Trained XGBoost model
  
## Results

### Crop Mapping
![Final Crop Map](Output/Final_CropMap_2024.png)

### NDVI Analysis
![NDVI Maps](Output/OUTPUT1_NDVI_Maps.png)

### Model Evaluation
![Confusion Matrix](Output/Confusion_Matrix_Final.png)

## Note
The original Sentinel-2 `.tif` files are not included because of their large size. The processed maps, analysis results and model files are available in the `Output` folder.

