import matplotlib.pyplot as plt
import numpy as np

def F(x, t, m):
    """
    Nonlinear algebraic equation F(x,t,m) = 0
    that must be solved at each time step.


    A solution satisfies F(x, t, m) = 0
    Fractional powers make the problem nonlinear and stiff

    Parameters
    ----------
    x : float
        Unknown variable (population size)
    t : float
        Time
    m : float
        Maximum population (carrying capacity)

    Returns
    -------
    float
        Residual of the nonlinear equation
    """
    return ((10*t/m - 1)*x
            + (t/4)*x**0.73
            - (t/(4*m))*x**1.73
            + 10*t)

def Fx(x, t, m):

    """
    Derivative of F with respect to x (Jacobian, ∂F/∂x).

    Fractional powers require x > 0

    This is needed for Newton's method:
        x_{k+1} = x_k - F(x_k)/F'(x_k)

    Parameters
    ----------
    x : float
        Current Newton iterate
    t : float
        Time
    m : float
        Maximum population

    Returns
    -------
    float
        Jacobian (scalar in this case)
    """
    return ((10*t/m - 1)
            + (0.73*t/4)*x**(-0.27)
            - (1.73*t/(4*m))*x**0.73)

def solve_time_series(t_array, m, x0, tol=1e-10, maxit=20):
    """
    Solves F(x,t,m)=0 for every time in t_array using
    time-marching + Newton's method.

    Parameters
    ----------
    t_array : ndarray
        Array of time points
    m : float
        Maximum population
    x0 : float
        Initial population at t = t_array[0]
    tol : float
        Newton convergence tolerance
    maxit : int
        Maximum Newton iterations per time step

    Returns
    -------
    ndarray
        Population x(t) at each time
    """
     
    x = np.zeros_like(t_array)
    x[0] = x0

    for n in range(1, len(t_array)):
        t = t_array[n]
        xn = x[n-1]

        for _ in range(maxit):
            r = F(xn, t, m)
            if abs(r) < tol:
                break

            J = Fx(xn, t, m)
            dx = -r / J

            alpha = 1.0
            while xn + alpha*dx <= 0:
                alpha *= 0.5

            xn += alpha*dx

        if xn >= m:
            xn = m

        x[n] = xn

    return x

maxPops = [20e3, 120e3, 600e3, 1e6, 3e6, 10e6, 20e6]
labels = ['20K', '120K', '600K', '1M', '3M', '10M', '20M']

fig1, ax1 = plt.subplots()
fig2, ax2 = plt.subplots()

ax1.set_xlabel('Time (seconds)')
ax1.set_ylabel(r'Relative population size')
ax1.axhline(1, c='gray', ls='--', label='Max')

ax2.set_xlabel('Time (seconds)')
ax2.set_ylabel('Population size (x1000)')
ax2.set_ylim([-1, 800])

t_array = np.arange(1800) # ticks (0.1 seconds)
x0 = 1 # initial guess

for i, maxPop in enumerate(maxPops):

    pop_evol = solve_time_series(t_array, maxPop, x0)
    ax1.plot(t_array/10, pop_evol/maxPop, label=f'{labels[i]}')
    ax2.plot(t_array/10, pop_evol/1e3, label=f'{labels[i]}')

ax1.legend()
ax1.grid()
ax2.legend(loc='center right')
ax2.grid()
plt.show()