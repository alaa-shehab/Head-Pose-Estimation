# Head Pose Estimation from Facial Landmarks
 
Predicts a person's head orientation (pitch, yaw and roll) from a single image or video frame, using facial landmarks and classical machine-learning regressors. Built as a machine-learning project during the ITI AI & Machine Learning diploma (2024).
 
## How it works
 
1. **Landmarks:** MediaPipe Face Mesh extracts 468 facial landmarks per face.
2. **Normalisation:** landmark coordinates are centred on the nose tip and divided by the nose-to-chin distance, so features don't depend on where the face is in the image or how large it is.
3. **Regression:** a separate regressor is trained for each angle.
4. **Visualisation:** predicted angles are drawn as 3D axes on the face, frame by frame for videos.
## Data
 
[AFLW2000-3D](http://www.cbsr.ia.ac.cn/users/xiangyuzhu/projects/3DDFA/main.htm): 2,000 face images with ground-truth pitch, yaw and roll (in radians). Images where MediaPipe finds no face are skipped. The data is split 80% train, 18% validation and 2% test.
 
## Results
 
Test-set mean absolute error, in radians (lower is better):
 
| Model | Pitch | Yaw | Roll | Mean |
| --- | --- | --- | --- | --- |
| Linear regression | 0.363 | 0.254 | 0.250 | 0.289 |
| Ridge | 0.156 | 0.088 | 0.251 | 0.165 |
| Lasso | 0.104 | 0.119 | 0.117 | 0.113 |
| **SVR (RBF kernel, grid search)** | **0.097** | **0.082** | **0.045** | **0.075** |
| Random forest | 0.165 | 0.099 | 0.071 | 0.112 |
| XGBoost | 0.185 | 0.373 | 0.227 | 0.262 |
| Gradient boosting | 0.248 | 0.248 | 0.161 | 0.219 |
| AdaBoost (decision trees) | 0.086 | 0.094 | 0.061 | 0.080 |
 
SVR gave the lowest mean error, about 0.075 rad (4.3°), and is the final model. AdaBoost was close on the test set but overfit heavily, with validation R² of −9.2 for pitch and −6.6 for roll.
 
**Caveats:** the test split is small (2% of the data), so the test errors are noisy. The validation scores, reported as R² in the notebook, are the more stable comparison.
 
## Running it
 
The notebook was built in Google Colab and reads AFLW2000-3D from Google Drive, so update the data path in the setup cells.
 
```bash
pip install mediapipe opencv-python scikit-learn xgboost scipy numpy pandas matplotlib moviepy
```
 
Open `ML1_Head_Pose_Estimation_Project.ipynb` and run the cells in order. The final cells apply the chosen SVR model to new images and videos; sample output videos are in `Output _Videos/`.
