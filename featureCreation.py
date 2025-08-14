import pandas as pd 
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error 


#load dataset 
data = pd.read_csv('bike_sharing_daily.csv')

#display dataset 
print("first five rows to reviews :\n",data.head())
print("information of dataset:\n",data.info())

#convert dteday to datetime format 
data['dteday'] = pd.to_datetime(data['dteday'])

#create new features 
data['day_of_week'] = data['dteday'].dt.day_name()
data['month'] = data['dteday'].dt.month_name()
data['year'] = data['dteday'].dt.year

#display new features 
print("\n new features added:\n")
print(data[['dteday', 'day_of_week', 'month', 'year']].head())

#select features and target 
x = data[['temp']]
y = data[['cnt']]

#apply polynomial transformation 
poly = PolynomialFeatures(degree=2, include_bias=False)
x_poly = poly.fit_transform(x)

#display the transformed features 
print("\n original and polynomial features:\n")
print(pd.DataFrame(x_poly, columns=['temp', 'temp^2']).head())

#split the datatset 
x_train, x_test, y_train, y_test = train_test_split(x,y , test_size=0.2, random_state=42)
x_poly_train, x_poly_test = train_test_split(x_poly, test_size=0.2, random_state=42)

#train and evaluate model with original features 
model_original = LinearRegression()
model_original.fit(x_train, y_train)
y_pred_original = model_original.predict(x_test)
mse_original = mean_squared_error(y_test, y_pred_original)

#train and evaluate model with polynomial features 
model_poly = LinearRegression()
model_poly.fit(x_train, y_train)
y_pred_poly = model_poly.predict(x_test)
mse_poly = mean_squared_error(y_test, y_pred_poly)

#compare results 
print("\n mean squared error with original features:", mse_original)
print("\n mean squared error with polynomial features:", mse_poly)



