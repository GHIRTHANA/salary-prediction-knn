from sklearn.neighbors import KNeighborsRegressor
import pandas as pd

df=pd.read_csv("Salary_Data.csv")
x=df[["YearsExperience"]]
y=df["Salary"]
model=KNeighborsRegressor(n_neighbors=3)
model.fit(x,y)
prediction=model.predict([[6.5]])
print("prediction:",prediction[0])