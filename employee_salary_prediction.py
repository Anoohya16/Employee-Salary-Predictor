# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %% [markdown]
# READ Data csv File

# %%
sal_data=pd.read_csv('Dataset09-Employee-salary-prediction.csv')
sal_data.head()

# %% [markdown]
# Number rows of Rows and Columns

# %%
sal_data.shape

# %% [markdown]
# LIST OF COLUMNS

# %%
sal_data.columns

# %% [markdown]
# RENAMING COLUMNS

# %%
sal_data.columns=['Age', 'Gender', 'Degree', 'Job_Title', 'Experience_years','Salary']
sal_data.columns    

# %% [markdown]
# INFORMANTION OF DATASETS

# %%
sal_data.dtypes

# %% [markdown]
# INFORMATION OF DATASET

# %%
sal_data.info()

# %% [markdown]
# DUPLICATED RECORDS IN DATA

# %%
sal_data[sal_data.duplicated()]

# %%
sal_data[sal_data.duplicated()].shape

# %% [markdown]
# DROPPING DUPLICATES FROM THE DATA

# %%
sal_data1=sal_data.drop_duplicates(keep='first')
sal_data1.shape

# %% [markdown]
# MISSING NULL VALUES IN EACH COLUMN

# %%
sal_data1.isnull().sum()

# %% [markdown]
# DROPPING MISSING VALUES FROM DATA 
# SEE THE SIZE AFTER DROPPING
# 

# %%
sal_data1.dropna(how='any',inplace=True)
sal_data1.shape

# %% [markdown]
# DATA VISUALIZATION
# 
# Statistics and Numeric Cols

# %%
sal_data1.describe()


# %% [markdown]
# Correlation Matrix among Numerical Features

# %%
correlation=sal_data1[['Age','Experience_years','Salary']].corr()
correlation

# %%
sns.heatmap(correlation,annot=True)

# %% [markdown]
# Data Visualization - BarCharts, BoxPlot , Histogram

# %%
sal_data1['Degree'].value_counts()

# %%
sal_data1['Degree'].value_counts().plot(kind='bar')

# %%
sal_data1['Gender'].value_counts().plot(kind='barh')

# %%
sal_data1['Age'].value_counts().plot(kind='hist')

# %%


# %%
sal_data1['Age'].value_counts().plot(kind='bar')

# %%
sal_data1['Job_Title'].value_counts()

# %%
sal_data1['Job_Title'].unique()

# %%
sal_data1.Age.plot(kind='hist')

# %%
sal_data1.Age.plot(kind='box')

# %%
sal_data1.Salary.plot(kind='box')

# %%
sal_data1.Salary.plot(kind='hist')

# %% [markdown]
# FEATURE ENGINEERING:
# 
# Label Encoding:

# %%
from sklearn.preprocessing import LabelEncoder

gender_encoder = LabelEncoder()
degree_encoder = LabelEncoder()
job_encoder = LabelEncoder()

# %%
sal_data1['Gender_Encode'] = gender_encoder.fit_transform(sal_data1['Gender'])

# %%
sal_data1['Degree_Encode'] = degree_encoder.fit_transform(sal_data1['Degree'])

# %%
sal_data1['Job_Title_Encode'] = job_encoder.fit_transform(sal_data1['Job_Title'])

# %% [markdown]
# Data After LabelEncoding

# %%
sal_data1.info()

# %%
sal_data1.head()

# %% [markdown]
# Feature Scalling

# %%
from sklearn.preprocessing import StandardScaler
age_scaler = StandardScaler()
experience_scaler = StandardScaler()

# %% [markdown]
# Data After Scalling:

# %%
sal_data1['Age_Scaled'] = age_scaler.fit_transform(sal_data1[['Age']])
sal_data1['Experience_years_scaled'] = experience_scaler.fit_transform(sal_data1[['Experience_years']])

# %%
sal_data1.head()

# %% [markdown]
# Dependent and Independent Features:

# %%
X= sal_data1[['Age_Scaled','Gender_Encode','Degree_Encode','Job_Title_Encode','Experience_years_scaled']]
Y=sal_data1['Salary']

# %%
X.head()

# %% [markdown]
# Splitting into Training and Testing

# %%
from sklearn.model_selection import train_test_split


# %%
x_train, x_test, y_train, y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# %%
x_train.shape , y_train.shape

# %%
x_test.shape, y_test.shape

# %% [markdown]
# Model Development

# %%
from sklearn.linear_model import LinearRegression

# %%
linear_regression_model = LinearRegression()

# %% [markdown]
# Model Training

# %%
linear_regression_model.fit(x_train,y_train)

# %% [markdown]
# Model Predictions

# %%
y_prediction_lr = linear_regression_model.predict(x_test)
y_prediction_lr

# %%
y_prediction_lr.shape

# %%
df=pd.DataFrame({'y_Actual':y_test,'y_Predicted': y_prediction_lr})
df

# %%
df['Error']=df['y_Actual']-df['y_Predicted']
df['abs_err']=abs(df['Error'])
Mean_abs_Error = df['abs_err'].mean()
df

# %%
Mean_abs_Error

# %% [markdown]
# Model Evaluation

# %%
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error,mean_squared_error

# %% [markdown]
# Model Accuracy

# %%
r2 = r2_score(y_test, y_prediction_lr)

print(f'R² Score = {round(r2,4)}')

# %% [markdown]
# 

# %%
print(f'Accuracy of the model = {round(r2_score(y_test,y_prediction_lr),4)*100}%')

# %% [markdown]
# Mean Absolute Error

# %%
round(mean_absolute_error(y_test,y_prediction_lr),2)
print(f'Mean absolute Error= {round(mean_absolute_error(y_test,y_prediction_lr),2)}')

# %% [markdown]
# Mean Squared Error

# %%
mse=round(mean_squared_error(y_test,y_prediction_lr),2)
print(f'Mean Square Error= {round(mean_squared_error(y_test,y_prediction_lr),2)}')

# %% [markdown]
# Root Mean Squared Error

# %%
print('Root Mean Square Error (RMSE) = ', mse**(0.5))

# %% [markdown]
# Coefficients:

# %%
linear_regression_model.coef_

# %% [markdown]
# Intercepts:

# %%
linear_regression_model.intercept_

# %%
sal_data1.head()

# %% [markdown]
# Custom Predictions:

# %%
Age1=age_scaler.transform([[49]])[0][0]
Age=5.86448677
Gender=0
Degree=2
Job_Title=22
Experience_years1=experience_scaler.transform([[15]])[0][0]
Experience_years=0.74415815

# %%
experience_scaler.transform([[15]])[0][0]

# %%
Emp_Salary = linear_regression_model.predict([[Age,Gender,Degree,Job_Title,Experience_years]])
Emp_Salary

# %%
print('Salary of that Employee with the above Attributes=', Emp_Salary[0])


