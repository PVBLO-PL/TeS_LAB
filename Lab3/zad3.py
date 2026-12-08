import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.integrate import solve_ivp
import scipy

m = 1
k = 1
b = 0.5 # watość zmieniana w zależności od tego dla jakiego tłumienia chcemy uzyskać odpowiedź układu
t_span = (0.0, 5.0)
t_eval = np.linspace(t_span[0], t_span[1], 250)
T = (t_span[1] - t_span[0])/250
omega0 = 1
L = np.array([2*omega0-0.5, omega0**2-omega0-0.75])
#S = scipy.signal.StateSpace([[0, 1], [-k/m, -b/m]], [[0], [1/m]], [[1, 0]], [[0]])

def sine(t):
    return np.sin(np.pi * t)

def model(t, z, u_func):
    x1, x2, x1_est, x2_est = z
    u = u_func(t)
    dx1 = x2
    dx2 = -k/m * x1 - b/m * x2 + 1/m * u
    dx1_est = x2_est + L[0] * (x1 - x1_est)
    dx2_est = -k/m * x1_est - b/m * x2_est + 1/m * u + L[1] * (x1 - x1_est)
    return [dx1, dx2, dx1_est, dx2_est]

# Rozwiązanie równań różniczkowych
sol = solve_ivp(model, t_span=t_span, y0=[0, 0, 0, 0], t_eval=t_eval, args=[sine])
x1, x2, x1_est, x2_est = sol.y
x2n = np.zeros_like(x1)
for n in range(x1.size-1):
    x2n[n] = (x1[n+1] - x1[n]) / T

plt.figure(0)
plt.plot(t_eval, x1, label='x1', color='blue')
plt.plot(t_eval, x2, label='x2', color='red')
plt.plot(t_eval, x1_est, '--', label='x1_est', color='orange')
plt.plot(t_eval, x2_est, '--', label='x2_est', color='green')
#plt.plot(t_eval, x2n, '-.', label='x2n')
plt.xlabel('t')
plt.ylabel('x')
plt.legend()
plt.grid(True)
plt.show()