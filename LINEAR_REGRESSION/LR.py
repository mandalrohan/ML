
import numpy as np
import matplotlib.pyplot as plt

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

# 1. Plot original points
plt.scatter(x, y)
plt.xlabel('X')
plt.ylabel('Y')
plt.savefig(r"C:\Users\KIIT\ML\LINEAR_REGRESSION\plot_points.png")
plt.show()

# 2. Linear Regression using formula
n = len(x)
m = (n*np.sum(x*y) - np.sum(x)*np.sum(y)) / (n*np.sum(x*x) - np.sum(x)**2)
c = (np.sum(y) - m*np.sum(x)) / n

y_pred = m*x + c

# 3. Plot regression line
plt.scatter(x, y)
plt.plot(x, y_pred)

plt.xlabel('X')
plt.ylabel('Y')
plt.savefig(r"C:\Users\KIIT\ML\LINEAR_REGRESSION\linear_regression.png")
plt.show()

print("Slope:", m)
print("Intercept:", c)
print("Regression Equation: y =", m, "x +", c)
