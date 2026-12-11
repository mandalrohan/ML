import numpy as np
import matplotlib.pyplot as plt

x1 = np.array([8.4,2,3.5,10.4,6.5,6.2,12.4,7,5.8,3,6,5.5,9,1.1,2.1,10,7,5,9.3,4.4])
x2 = np.array([8,6.5,6.2,5,6.5,7.3,6.4,6,6.1,5.4,7.3,6.6,6.5,5.8,7.1,8.5,5.5,5,7.9,4.5])
x3 = np.array([1,8.5,6.5,1.5,7.5,4.5,4,10,3,11,4.5,5.5,2.5,7,9,2,3,4.5,3,7.9])
y = np.array([35,10,9,30,20,23,28,8,29,4,18,14,32,6,8,37,25,15,30,10])

# 1.Plot original points
plt.scatter(x1, y, color="red", label="X1")
plt.scatter(x2, y, color="blue", label="X2")
plt.scatter(x3, y, color="green", label="X3")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Multiple Regression Data Plot")
plt.legend()

plt.savefig("multiple_regression_plot.png")
plt.show()

# 2. Multiple Regression
# 2. Multiple Regression

X = np.column_stack((np.ones(len(x1)), x1, x2, x3))

B = np.linalg.inv(X.T @ X) @ X.T @ y

y_pred = X @ B

print("Coefficients:", B)

plt.scatter(y, y_pred, color="blue")
plt.plot(y, y, color="red")

plt.xlabel("Actual Y")
plt.ylabel("Predicted Y")
plt.title("Multiple Regression")

plt.savefig("multiple_regression.png")
plt.show()