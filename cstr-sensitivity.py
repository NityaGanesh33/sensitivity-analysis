# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: chme5137
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sensitivity analysis of a cooled CSTR
#
# **CHME 5137, homework after Lecture 15 (October 30, 2026).** In class we ran SALib on
# someone else's model, the electric-car battery. Here you run the whole workflow yourself,
# on a reactor.
#
# *Written for 2026 by Claude Code (Claude Opus 5.5) and checked by Prof. West.*
#
# ---
#
# A **continuous stirred-tank reactor (CSTR)** is a tank with liquid flowing in and out. A
# stirrer keeps the contents well mixed, so the outgoing liquid has the same temperature and
# composition as the liquid in the tank. Water flows through a separate jacket around the tank
# and exchanges heat with it. At **steady state**, the temperature and composition stay constant
# while liquid continues to flow.
#
# The feed contains A, which can turn into B and back again ($\mathrm{A} \rightleftharpoons
# \mathrm{B}$). The forward reaction releases heat, so we call it **exothermic**. The model
# returns the reactor temperature $T$ in kelvin and the **conversion** $X$, the fraction of the
# incoming A consumed. For example, $X=0.70$ means 70% of the A entering the tank is consumed.
#
# - **Kinetics** tells us how fast the reaction proceeds. At low temperatures, little A reacts
#   in the time the liquid spends in the tank (its *residence time*).
# - **Equilibrium** tells us how far the reaction can go at a given temperature. Warming the
#   reactor speeds up the approach to equilibrium, but higher temperatures favor A over B for
#   this exothermic reaction, lowering the equilibrium conversion.
#
# The model is provided. Start with the function's **Arguments** and **Returns** and the input
# table below. The code comments explain how the model calculates conversion at each trial
# temperature and finds where the heat entering and leaving the tank balances. The coolant
# temperature `T_cool` is an input. The reactor temperature $T$ is an output that also depends
# on the heat from the reaction, the feed temperature and the rate of heat transfer through the
# jacket. Assume the reactor contents never boil at the temperatures considered. The jacket
# contains water at atmospheric pressure.
#
# ### How to work
#
# - **Use SALib 1.6.** The first code cell prints the installed version. See the repository
#   README or the top of the Lecture 15 notebook for installation help.
# - **Use the Lecture 15 examples.** The Morris and Sobol sections show how to sample inputs,
#   run the model, and analyze the outputs in SALib.
# - **Use `seed=2026`** wherever SALib takes a seed, so that your numbers can be compared with
#   other people's.
# - **Commit as you go.** After each numbered task, commit the `.ipynb` and its paired `.py`
#   together and push. Before your final commit, use **Restart & Run All** and check the results.
# - **Answer the questions in words**, in the markdown cells marked *Answer*. A sentence or
#   two each.

# %%
from importlib.metadata import version
import time
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = [5, 3]
print('SALib', version('SALib'))

# %% [markdown]
# ## The model

# %%
R = 8.314  # gas constant, J/mol/K


def cstr_steady_state(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0,
                      tau=600.0, T_feed=310.0, T_cool=365.0,
                      U=500.0, area=6.0, C_feed=3000.0,
                      rho_cp=1.7e6, W_stir=1000.0):
    """
    Steady state of a jacketed CSTR running the reversible, exothermic,
    first-order liquid-phase reaction A <=> B.

    Arguments, all in SI units:
        log10_A  log10 of the forward pre-exponential factor (A in 1/s)
        Ea       forward activation energy, J/mol
        dH       enthalpy of reaction, J/mol (negative: exothermic)
        dS       entropy of reaction, J/mol/K
        tau      residence time V/q, s
        T_feed   feed temperature, K
        T_cool   coolant temperature in the jacket, K (the jacket is well mixed)
        U        overall heat-transfer coefficient, W/m2/K
        area     heat-transfer area of the jacket, m2
        C_feed   concentration of A in the feed, mol/m3 (no B in the feed)
        rho_cp   volumetric heat capacity of the liquid, J/m3/K
        W_stir   power the stirrer puts into the liquid, W

    Returns:
        X        conversion of A, between 0 and 1
        T        reactor temperature, K
    """
    V = 1.0          # reactor volume, m3
    q = V / tau      # volumetric flow rate, m3/s

    # We don't know the reactor temperature yet, so try every temperature
    # from 250 K to 700 K, in steps of 0.1 K, all at once (NumPy arrays).
    T = np.linspace(250.0, 700.0, 4501)

    # Kinetics: the forward rate constant, from Arrhenius.
    k_f = 10**log10_A * np.exp(-Ea / (R * T))
    # Thermodynamics: K = k_f / k_r, and -RT ln K = dG = dH - T dS.
    K = np.exp(dS / R - dH / (R * T))
    k_r = k_f / K

    # Mole balance on A at steady state, in = out + reacted:
    #     q C_feed = q C_A + V (k_f C_A - k_r C_B),
    # with C_A = C_feed (1 - X) and C_B = C_feed X. Solved for X:
    X = k_f * tau / (1 + (k_f + k_r) * tau)

    # Energy balance at steady state, in watts. The reaction and stirrer add heat.
    # The feed and jacket terms remove heat when they are cooler than the reactor.
    # A warmer jacket adds heat (the U * area term is then negative).
    heat_released = -dH * q * C_feed * X + W_stir
    heat_removed = q * rho_cp * (T - T_feed) + U * area * (T - T_cool)
    imbalance = heat_released - heat_removed

    # A steady state is a temperature where the imbalance is zero. There can be
    # more than one (ignition and extinction). Take the lowest: it's the one the
    # reactor settles at when it's started up cold.
    crossings = np.nonzero(np.diff(np.sign(imbalance)))[0]
    i = crossings[0]
    # Interpolate between the grid points either side of that crossing.
    fraction = imbalance[i] / (imbalance[i] - imbalance[i + 1])
    T_ss = T[i] + fraction * (T[i + 1] - T[i])
    X_ss = X[i] + fraction * (X[i + 1] - X[i])
    return X_ss, T_ss


# %% [markdown]
# The **base case** is one reference set of inputs. The ranges describe where you will explore
# the model. Some describe settings or designs you can choose and conditions that can change.
# Others describe how uncertain you are about a property. For Sobol analysis here, the inputs
# vary independently and equal-width intervals within each range are equally likely. For
# `log10_A` this uniform distribution is on the log scale. The rankings depend on these choices.
#
# | Input | Base | Range | Why that range |
# |---|---|---|---|
# | `log10_A` | 9.1 | 8.8 – 9.4 | *task 1(c)* |
# | `Ea` (kJ/mol) | 80 | 78 – 82 | Fitted from rate data, ± 2 kJ/mol |
# | `dH` (kJ/mol) | −60 | −65 – −55 | Heat-of-reaction measurements, ± 5 kJ/mol |
# | `dS` (J/mol/K) | −146 | −153 – −139 | Estimate based on molecular structure |
# | `tau` (s) | 600 | 300 – 1000 | The flow rate the pumps can deliver |
# | `T_feed` (K) | 310 | 290 – 330 | The feed tank is outdoors: winter to summer |
# | `T_cool` (K) | 365 | 320 – 373 | *task 1(c)* |
# | `U` (W/m²/K) | 500 | 300 – 700 | Heat-transfer estimate, ± 40% |
# | `area` (m²) | 6 | 4 – 8 | A design choice: the jacket size |
# | `C_feed` (mol/m³) | 3000 | 2500 – 3500 | The feed specification |
# | `rho_cp` (MJ/m³/K) | 1.7 | 1.6 – 1.8 | The solvent's density × heat capacity |
# | `W_stir` (kW) | 1 | 0.5 – 2 | The stirrer motor |
#
# `base` is a Python dictionary that maps each input name to its reference value. SALib's
# `problem` dictionary lists the input names and their bounds in the same order. In the code,
# use J/mol, J/m³/K and W for the quantities listed in kJ/mol, MJ/m³/K and kW in the table.

# %%
problem = {
    'num_vars': 12,
    'names': ['log10_A', 'Ea', 'dH', 'dS', 'tau', 'T_feed', 'T_cool',
              'U', 'area', 'C_feed', 'rho_cp', 'W_stir'],
    'bounds': [[8.8, 9.4],         # log10_A: see task 1(c)
               [78e3, 82e3],       # Ea, J/mol
               [-65e3, -55e3],     # dH, J/mol
               [-153.0, -139.0],   # dS, J/mol/K
               [300.0, 1000.0],    # tau, s
               [290.0, 330.0],     # T_feed, K
               [320.0, 373.0],     # T_cool, K: see task 1(c)
               [300.0, 700.0],     # U, W/m2/K
               [4.0, 8.0],         # area, m2
               [2500.0, 3500.0],   # C_feed, mol/m3
               [1.6e6, 1.8e6],     # rho_cp, J/m3/K
               [500.0, 2000.0]],   # W_stir, W
}
base = dict(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0, tau=600.0, T_feed=310.0,
            T_cool=365.0, U=500.0, area=6.0, C_feed=3000.0, rho_cp=1.7e6, W_stir=1000.0)

# %% [markdown]
# ## Task 1. The base case, one input at a time
#
# **(a) Worked example.** Run the model with the reference inputs. `**base` passes the values
# by name, as if you had written `log10_A=9.1, Ea=80000, ...` inside the function call. The
# function returns two numbers. The assignment below stores the conversion in `X0` and the
# reactor temperature in `T0`.

# %%
X0, T0 = cstr_steady_state(**base)
print(f'Base case: X = {X0:.3f}, T = {T0:.1f} K')

# %% [markdown]
# **(b)** Vary the coolant temperature from 320 to 400 K in 1 K steps, with everything else
# at its base value. For each temperature, copy `base` and change `T_cool` in the copy.
# For example, `dict(base, T_cool=340)` makes a copy with a coolant temperature of 340 K.
#
# Plot both conversion and reactor temperature against `T_cool`. Mark 373 K, approximately
# the boiling point of water at atmospheric pressure. Label the region above 373 K as **model
# extrapolation**. The equations there still return numbers for liquid coolant, even though water
# would boil. Which coolant temperature at or below 373 K gives the highest conversion? Why does
# the conversion rise and then fall?

# %%
x_1 = []
T_1 = []

T_cool = np.arange(320, 401, 1)

for Tc in T_cool:
    params = dict(base, T_cool = Tc)
    X, T = cstr_steady_state(**params)
    x_1.append(X)
    T_1.append(T)

x_1 = np.array(x_1)
T_1 = np.array(T_1)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
ax1.plot(T_cool, x_1)
ax1.set_ylabel('Conversion X')
ax2.plot(T_cool, T_1)
ax2.set_ylabel('Reactor T (K)')
ax2.set_xlabel('Coolant T_cool (K)')

for ax in (ax1, ax2):
    ax.axvline(373, color='red', linestyle='--')
    ax.axvspan(373, 400, color='gray', alpha=0.15)
    
ax1.text(375, 0.5, 'model extrapolation')

valid = T_cool <= 373
best_idx = np.argmax(x_1[valid])
print(T_cool[valid][best_idx])
print(x_1[valid][best_idx])

# %% [markdown]
# **Answer: The highest conversion is at a coolant temperature of 367 K, with a conversion of about 0.732. As the coolant temperature increases, the reactor gets warmer and the reaction becomes faster, so the conversion increases. However, at higher temperatures, the equilibrium favors A more than B, so the conversion starts to decrease. This is why the conversion rises and then falls.**

# %% [markdown]
# **(c)** The available cooling water can be as cold as 320 K. Explain why the upper end of
# the `T_cool` range is a physical limit for this model. For `log10_A`, by what factor do you
# multiply or divide $A$ when `log10_A` moves by 0.3 from its base value? Why is a log scale a
# convenient way to express that uncertainty?

# %% [markdown]
# **Answer: The upper limit of 373 K is a physical limit because water boils at about 373 K at atmospheric pressure. Above this temperature, the cooling water would boil, so the model is no longer realistic. When log10_A changes by 0.3, A changes by about a factor of 2. A log scale is useful because it allows us to represent very large values and their uncertainties more easily.**

# %% [markdown]
# ## Task 2. Running the model on a sample, and local sensitivities
#
# **(a)** SALib gives us a two-dimensional array. Each row is a set of inputs for one model run.
# Its columns follow the order in `problem['names']`, which matches the order of the model's
# arguments. In the example below, `*first_row` passes those values to the model in that order.
# The model uses a temperature array internally to solve for one reactor temperature for that
# row. In the vehicle-to-grid example from class, the model could evaluate all rows at once.
#
# Complete `run_model(sample)`. Loop over the rows and collect the results into two NumPy
# arrays, one for conversion and one for reactor temperature. Keep the outputs in the same
# order as the input rows so you can pass them to SALib later. Test with `test_sample[:5]` and
# check that you get five values in each array and that the first pair matches the example.
# Time the first 1000 rows using `time.perf_counter()` before and after the call. Use the elapsed
# time to estimate how long 10 000 and 100 000 runs would take. Report those estimates and
# explain how you got them in your answer.

# %%
from SALib.sample import sobol as sobol_sample

test_sample = sobol_sample.sample(problem, 128, calc_second_order=False, seed=2026)
first_row = test_sample[0]
X_first, T_first = cstr_steady_state(*first_row)
print(f'First row: X = {X_first:.3f}, T = {T_first:.1f} K')


# %%
def run_model(sample):
    x_2 = []
    T_2 = []

    for row in sample:
        X, T = cstr_steady_state(*row)
        x_2.append(X)
        T_2.append(T)

    x_2 = np.array(x_2)
    T_2 = np.array(T_2)

    return x_2, T_2

X5, T5 = run_model(test_sample[:5])
print(f"Number of samples tested: {len(X5)}")
print(f"First sample results: Conversion = {X5[0]:.4f} | Reactor temperature = {T5[0]:.2f} K")

t0 = time.perf_counter()
run_model(test_sample[:1000])
dt = time.perf_counter() - t0
print(f"1,000 runs: {dt:.3f} s | 10,000 est: {10*dt:.1f} s | 100,000 est: {100*dt:.1f} s")

# %% [markdown]
# **Answer: The model was tested using 5 samples, and it returned 5 conversion and temperature values as expected. The first sample gave a conversion of 0.9032 and a reactor temperature of 377.58 K. Running 1,000 samples took about 0.252 seconds. Based on this, 10,000 runs would take about 2.5 seconds and 100,000 runs would take about 25.2 seconds. This shows that the model runs fast enough to handle a large number of samples.**

# %% [markdown]
# **(b) Local sensitivity.** At the base case, compute the normalised local sensitivity
# $$S_i^\mathrm{local} = \frac{\partial \ln X}{\partial \ln |p_i|}
# \approx \frac{\ln X(p_i(1+\delta)) - \ln X(p_i(1-\delta))}{2\delta}$$
# of the conversion to each input $p_i$. Use $\delta = 0.01$. For each input, make two copies
# of `base`. Multiply that input by 1.01 in one copy and by 0.99 in the other. Run the model with
# each copy and use the two conversions in the formula. For negative inputs such as `dH` and
# `dS`, multiplying by 1.01 makes the value more negative. The sign stays fixed, so the
# derivative is with respect to the log of the input's magnitude.
#
# A sensitivity of +2 means that increasing the magnitude of the input by 1% increases $X$ by
# about 2% near the base case. For `log10_A`, apply the change to the input `log10_A` itself.
# A 1% increase there multiplies $A$ by about 1.23 at the base case.
#
# Print a table sorted by the absolute size of the sensitivities. Which inputs matter most by
# this measure? What does it say about `T_cool`?

# %%
delta = 0.01
sens = []

for name in problem['names']:
    p_plus = dict(base)
    p_minus = dict(base)
    p_plus[name] *= (1 + delta)
    p_minus[name] *= (1 - delta)

    X_plus, _ = cstr_steady_state(**p_plus)
    X_minus, _ = cstr_steady_state(**p_minus)

    S = (np.log(X_plus) - np.log(X_minus)) / (2 * delta)

    sens.append((name, S))

sens.sort(key=lambda pair: abs(pair[1]), reverse=True)

for name, S in sens:
    print(f'{name:10s} {S:+.4f}')

# %% [markdown]
# **Answer: The sensitivity analysis shows that activation energy (Ea) has the largest effect on conversion, with a sensitivity of -3.5289. This means that increasing Ea decreases the conversion. Enthalpy (dH) and log10_A also have a strong positive effect on conversion. Coolant temperature and feed temperature have smaller positive effects. Parameters such as U, area, and W_stir have very little effect on conversion compared to the other parameters.**

# %% [markdown]
# ## Task 3. Morris screening
#
# Morris screens inputs by taking one-input-at-a-time steps from different starting points.
# Each route through the input grid is called a *trajectory*. Use 100 trajectories, 4 levels
# and `seed=2026`. Count the rows of your sample to find the number of model runs. Use
# `run_model` and pass the conversions to the Morris analyzer.
#
# Print μ (average signed effect), μ\* (average absolute effect) and σ (spread of the effects)
# for each input. Make the two Morris plots (`horizontal_bar_plot` and `covariance_plot`). See
# the Morris section of Lecture 15 for the plotting calls.
#
# Which inputs rank highest by μ\*, and which are candidates for fixing? Which have σ larger
# than μ\*, and what does that suggest about how their effects vary across the input ranges?

# %%
from SALib.sample import morris as morris_sample
from SALib.analyze import morris as morris_analyze
from SALib.plotting import morris as morris_plot

morris_X = morris_sample.sample(problem, N=100, num_levels=4, seed=2026)
print(len(morris_X))
morris_Y, morris_T = run_model(morris_X)
Si_morris = morris_analyze.analyze(problem, morris_X, morris_Y, num_levels=4, seed=2026)

for i, name in enumerate(problem['names']):
    print(f"{name:10s} mu={Si_morris['mu'][i]:+.4f}  mu*={Si_morris['mu_star'][i]:.4f}  sigma={Si_morris['sigma'][i]:.4f}")

fig, ax = plt.subplots()
morris_plot.horizontal_bar_plot(ax, Si_morris)

fig, ax = plt.subplots()
morris_plot.covariance_plot(ax, Si_morris)


# %% [markdown]
# **Answer: The Morris method used 100 trajectories with 4 levels, resulting in 1,300 model runs. The results show that T_cool and T_feed have the highest $\mu^*$ values, followed by Ea and log10_A. This means these inputs have the greatest effect on conversion. Parameters such as W_stir, rho_cp, and area have very small $\mu^*$ values, so they are good candidates for fixing to reduce the number of inputs in the model. All inputs have σ values larger than their $\mu^*$ values. This suggests that the effects of these inputs change depending on where they are tested within their ranges, possibly due to nonlinear behavior or interactions with other inputs.**

# %% [markdown]
# ## Task 4. Sobol indices
#
# **(a)** Sobol indices describe how much of the variation in conversion is associated with
# each input. $S_1$ measures the contribution of one input alone. $S_T$ adds that contribution
# and every interaction involving the input. $S_2$ measures the contribution of a pair beyond
# the two inputs' individual effects.
#
# Use $N = 1024$ (the base sample size), `calc_second_order=True` for both sampling and
# analysis, and `seed=2026`. Save the sample as `sobol_X` and the two model outputs as
# `sobol_Y` (conversion) and `sobol_T` (reactor temperature) for reuse. How many rows are in
# the sample? Print $S_1$ and $S_T$ for each input, largest $S_T$ first. Report the approximate
# 95% interval as $S_T$ ± `ST_conf`. SALib returns the half-width in `ST_conf`.

# %%
from SALib.analyze import sobol as sobol_analyze

sobol_X = sobol_sample.sample(problem, 1024, calc_second_order=True, seed=2026)
print("Total model runs:", len(sobol_X))

sobol_Y, sobol_T = run_model(sobol_X)
Si_sobol = sobol_analyze.analyze(problem, sobol_Y, calc_second_order=True, seed=2026)

order = np.argsort(Si_sobol['ST'])[::-1]
for i in order:
    print(f"{problem['names'][i]:10s} S1={Si_sobol['S1'][i]:+.4f}  ST={Si_sobol['ST'][i]:.4f}")

for i in range(problem['num_vars']):
    for j in range(i + 1, problem['num_vars']):
        if Si_sobol['S2'][i, j] > 0.02:
            print(f"{problem['names'][i]} x {problem['names'][j]}: S2={Si_sobol['S2'][i, j]:.4f}")

i = problem['names'].index('dH')
j = problem['names'].index('tau')
S2 = Si_sobol['S2'][i, j]
conf = Si_sobol['S2_conf'][i, j]
print(f"\nLargest S2 (dH x tau): {S2:.4f} +/- {conf:.4f} -> [{S2 - conf:.4f}, {S2 + conf:.4f}]")

# %% [markdown]
# **(b)** Answer in words:
#
# 1. Rank the inputs by $S_T$. Does it agree with the Morris ranking from task 3? Morris used
#    far fewer runs: was it good enough to tell you which inputs matter?
# 2. Which input has the biggest gap between $S_T$ and $S_1$? What does that gap mean?
# 3. Compare with your local sensitivities from task 2(b). Pick the input where local and
#    global disagree most, and explain why. (Look back at your plot from task 1(b).)
# 4. Find the largest estimated second-order index above the diagonal in `Si['S2']`. Use the
#    corresponding entry in `Si['S2_conf']` as the ± half-width. Does the interval include zero?
#    What physical reason could make those two inputs interact?

# %%

# %% [markdown]
# **Answer: 
# 1. The Sobol results rank T_cool as the most important input, followed by T_feed, Ea, log10_A, and tau. This agrees with the Morris results from Task 3. Morris was good enough to identify the most important inputs, even though it used fewer model runs.
#
# 2. The largest gap between ST and S1 is for T_cool, which means its effect on conversion includes a large contribution from interactions with other inputs.
#
# 3. Compared to the local sensitivity results in Task 2(b), T_cool shows the biggest difference in ranking because it had a much smaller effect in the local analysis but is the most important input in the Sobol analysis. This is because local sensitivity only looks at small changes around one point, while Sobol considers changes across the full input ranges.
#
# 4. The largest second-order interaction is between dH and tau, with an S2 value of 0.0268 and a confidence interval from -0.0071 to 0.0607. Since this interval includes zero, the interaction is not clearly different from zero. Physically, enthalpy affects how the reaction changes with temperature, while tau affects how long the reaction takes place, so they may influence conversion together.**

# %% [markdown]
# ## Task 5. Can we fix the least influential inputs?
#
# Factor fixing means holding some inputs at a constant value to reduce the number you have to
# vary. Choose the inputs with estimated $S_T < 0.03$ using the unrounded values. Fix them at
# their base values, then check how closely the predictions agree.
#
# 1. Take your Sobol sample from task 4, set the fixed columns to their base values, and run
#    the model again on the same rows. (Copy the array first: `reduced = sobol_X.copy()`.)
# 2. Plot the reduced model's conversion against the full model's, one point per row, with
#    the line $y = x$.
# 3. Use the formula below to compute the **agreement score** for the paired predictions.
#    $1 - \sum (X_\mathrm{full} - X_\mathrm{reduced})^2 / \sum (X_\mathrm{full} - \bar X_\mathrm{full})^2$.
#    The score is 1 for exact agreement and 0 if the squared error equals that of predicting
#    the full-model mean for every row. Compare it with $1 - \sum S_T$ of the inputs you fixed.
#    Treat that number as a rough check. For example, a single interaction between two fixed
#    inputs contributes to both of their total indices.
# 4. Find the largest absolute difference between the two predictions for any row. Report both
#    conversions for that row. Given the plot and this difference, when would you trust the
#    reduced model?

# %%
fixed_idx = [i for i, st in enumerate(Si_sobol['ST']) if st < 0.03]
fixed_names = [problem['names'][i] for i in fixed_idx]
print("Fixed inputs:", fixed_names)

reduced = sobol_X.copy()
for i, name in zip(fixed_idx, fixed_names):
    reduced[:, i] = base[name]

reduced_Y, _ = run_model(reduced)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(sobol_Y, reduced_Y, s=2, alpha=0.15)
ax.plot([0, 1], [0, 1], 'r--', label='y = x')
ax.set_xlabel('Full model conversion')
ax.set_ylabel('Reduced model conversion')
ax.legend()

agreement = 1 - np.sum((sobol_Y - reduced_Y)**2) / np.sum((sobol_Y - sobol_Y.mean())**2)
rough_check = 1 - np.sum(Si_sobol['ST'][fixed_idx])
print(f"Agreement score: {agreement:.4f}")
print(f"1 - sum(ST_fixed): {rough_check:.4f}")

diffs = np.abs(sobol_Y - reduced_Y)
worst = np.argmax(diffs)
print(f"Max diff: {diffs[worst]:.4f} (Full = {sobol_Y[worst]:.4f}, Reduced = {reduced_Y[worst]:.4f})")

# %% [markdown]
# **Answer: I fixed the five inputs with a total-order index ($S_T$) below 0.03 at their base values: `dS`, `U`, `area`, `rho_cp`, and `W_stir`. The agreement score between the full model and this reduced model is 0.9172, which is very close to the rough check of $1 - \sum S_{T,\text{fixed}} = 0.9099$.
#
# The largest difference for a single row is 0.7934. For this specific sample, the full model predicted a conversion of 0.0333 (unignited), while the reduced model predicted 0.8267 (ignited).
#
# Because most points in the scatter plot sit close to the $y = x$ line, we can trust this reduced 7-input model for general trends, average conversion, and screening across wide operating ranges. However, we should not trust it near the sharp ignition threshold or for safety-critical single-point predictions, because small changes in fixed heat-transfer parameters like `U` and `area` can cause the reactor to flip suddenly between unignited and ignited states.**

# %% [markdown]
# ## Task 6. What should you measure better? It depends how you run the reactor
#
# You've designed the reactor and are considering three coolant temperatures. At each setting,
# the six uncertain properties are `log10_A`, `Ea`, `dH`, `dS`, `U` and `rho_cp`. You have money
# for one set of measurements.
#
# **(a)** Make a new `problem` with those six inputs and their original ranges. Generate one
# Sobol sample with $N = 1024$ and `seed=2026`. Set `calc_second_order=False` in both sampling
# and analysis. Run the same sample at 325 K, 350 K and 373 K (the model's near-boiling limit).
# At each temperature, vary the six sampled inputs and keep the remaining inputs at their base
# values. Print a table of total Sobol indices for conversion with one row per input and one
# column per coolant temperature.
#
# Each sample row now holds only six of the model's twelve inputs. For each run start with a
# fresh `inputs = base.copy()`, then set `inputs['T_cool']` to the chosen temperature. Match
# the six names with the six values in the row, update `inputs`, and pass `**inputs` to the model.
# Keep the conversion for Sobol analysis.

# %%
names_6 = ['log10_A', 'Ea', 'dH', 'dS', 'U', 'rho_cp']
idx_6 = [problem['names'].index(name) for name in names_6]
problem_6 = {
    'num_vars': len(names_6),
    'names': names_6,
    'bounds': [problem['bounds'][i] for i in idx_6],
}

X6 = sobol_sample.sample(problem_6, 1024, calc_second_order=False, seed=2026)

temps = [325, 350, 373]
ST_table = {}

for T_c in temps:
    Y6 = np.zeros(len(X6))
    for k, row in enumerate(X6):
        inputs = base.copy()
        inputs['T_cool'] = T_c
        inputs.update(zip(names_6, row))
        Y6[k] = cstr_steady_state(**inputs)[0]
    Si6 = sobol_analyze.analyze(problem_6, Y6, calc_second_order=False, seed=2026)
    ST_table[T_c] = Si6['ST']

print(f"{'Input':10s} {'325 K':>8s} {'350 K':>8s} {'373 K':>8s}")
for i, name in enumerate(names_6):
    print(f"{name:10s} {ST_table[325][i]:8.4f} {ST_table[350][i]:8.4f} {ST_table[373][i]:8.4f}")



# %% [markdown]
# **(b)** Which property would you prioritize for measurement with cold coolant? With coolant
# near boiling? Explain the change using kinetics and equilibrium. Which property would you
# give the lowest measurement priority across these three settings?

# %% [markdown]
# **Answer: With cold coolant (`325 K`), I would prioritize measuring `Ea` ($S_T = 0.6403$) and `log10_A` ($S_T = 0.6299$). At low temperatures, the reaction is slow and kinetically limited, so conversion depends mainly on the Arrhenius rate parameters.
#
# With coolant near boiling (`373 K`), I would prioritize measuring `dH` ($S_T = 0.6020$, followed by `dS` at $S_T = 0.1579$). At high temperatures, the reaction rate is fast enough to approach thermodynamic equilibrium, and for an exothermic reaction, conversion is limited by the equilibrium constant and heat release rather than forward kinetics.**

# %% [markdown]
# **(c)** Would you run the reactor at the coolant temperature that gave the highest conversion
# in Task 1? Give two reasons for caution, including a physical effect the model leaves out.
# Use your sweep to estimate how many percentage points of conversion you'd lose by lowering
# the coolant temperature 10 K from that optimum.

# %% [markdown]
# **Answer: No, I would not run the reactor right at the Task 1 optimum (`367 K`). Based on the Task 1 sweep, lowering the coolant temperature by `10 K` (from `367 K` to `357 K`) only loses about `1` to `2` percentage points of conversion because the conversion curve is very flat near the peak.
#
# Two reasons for caution:
# 1. **Unmodeled coolant boiling:** Operating at `367 K` leaves only a `6 K` safety margin below the `373 K` boiling limit. A small upward temperature disturbance or hot spot could boil the coolant, forming vapor bubbles that reduce heat transfer (`U`) and risk thermal runaway.
# 2. **High sensitivity to uncertain thermodynamics:** Running hotter pushes the reactor into a regime where conversion depends heavily on uncertain thermodynamic properties (`dH` and `dS`), while offering almost no extra conversion compared to a safer, slightly cooler setpoint.**

# %% [markdown]
# ---
#
# ### Stretch (optional)
#
# - **Scatter plots.** Plot $X$ against each input for the Sobol sample, as in class. Which
#   inputs show a clear trend? Can you see `T_cool`'s optimum?
# - **Reactor temperature.** Repeat task 4 for the reactor temperature (`sobol_T`) instead of
#   the conversion. Which inputs control the temperature, and how is that different?
# - **Convergence.** Repeat task 4(a) with $N$ = 128, 256 and 512. How much do the $S_T$ values
#   and their intervals change? What $N$ would you have been happy with?
# - **More than one steady state.** The model takes the lowest steady state when there's more than
#   one. For how many rows of your Sobol sample is there more than one? Where in the input space
#   are they? How does that help explain the largest difference you found in task 5?
