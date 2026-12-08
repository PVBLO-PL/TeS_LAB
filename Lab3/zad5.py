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

def dist_sin2(t):
    return np.sin(4 * np.pi * t)**2

def zero_func(t):
    return 0.0

def model(t, z, u_func, ud_func, yd_func):
    x1, x2, x1_est, x2_est = z
    u = u_func(t)
    ud = ud_func(t)
    yd = yd_func(t)
    
    # Obiekt rzeczywisty (uwzględnia zaburzenie procesu ud)
    dx1 = x2
    dx2 = -k/m * x1 - b/m * x2 + 1/m * (u + ud)
    
    # Pomiar wyjścia (obciążony błędem pomiarowym yd)
    y_meas = x1 + yd
    
    # Obserwator Luenbergera (widzi tylko nominalne u oraz zaszumione y_meas)
    dx1_est = x2_est + L[0] * (y_meas - x1_est)
    dx2_est = -k/m * x1_est - b/m * x2_est + 1/m * u + L[1] * (y_meas - x1_est)
    
    return [dx1, dx2, dx1_est, dx2_est]

# Rozwiązanie równań różniczkowych
ud_active = zero_func
yd_active = dist_sin2

sol = solve_ivp(model, t_span=t_span, y0=[0, 0, 0, 0], t_eval=t_eval, args=[sine, ud_active, yd_active])
x1, x2, x1_est, x2_est = sol.y

y_meas_eval = x1 + yd_active(t_eval)

x2n = np.zeros_like(y_meas_eval)
for n in range(y_meas_eval.size-1):
    x2n[n] = (y_meas_eval[n+1] - y_meas_eval[n]) / T

plt.figure(0)
plt.plot(t_eval, x1, label='x1')
plt.plot(t_eval, x2, label='x2')
plt.plot(t_eval, x1_est, '--', label='x1_est')
plt.plot(t_eval, x2_est, '--', label='x2_est')
#plt.plot(t_eval, x2n, '-.', label='x2n')
plt.xlabel('t')
plt.ylabel('x')
plt.legend()
plt.grid(True)
plt.show()