# Regression Simulation Study

A small simulation project I did alongside my BSc in Financial Mathematics at the University of Surrey, after the Linear Statistical Models module. It is not coursework. I used AI to help write and debug the code, and I checked the results against known values.

My goal was to see in practice what goes wrong with ordinary least squares when predictors are correlated and the noise is not constant, and whether ridge and lasso help. The data are simulated: 500 observations, 11 predictors with correlation 0.7^|i-j|, only three of them with non-zero coefficients, and noise whose size depends on the first predictor.

## What I looked at
- **Standard errors.** OLS with classical and HC3 robust standard errors. Over 300 replications, the 95% confidence interval for the first coefficient covered the true value about 88% of the time with classical errors and about 95% with HC3.
- **Ridge and lasso.** Chosen by cross-validation and compared with OLS on coefficient error and out-of-sample prediction error. Lasso had the lowest coefficient error and picked up the three true predictors almost every time, though it also kept about 47% of the irrelevant ones.
- **Diagnostics.** Variance inflation factors and a Breusch-Pagan test that I wrote by hand. The test gave p = 0.99 on one dataset, so it completely missed the non-constant variance. That makes sense once you see that the noise depends on |X1|, which is not linear in the predictors, and the poor coverage of the classical intervals shows the problem was there all along.

## Running it
```
pip install -r requirements.txt
python regression_study.py
```
It writes `results.json` and the figure. The random seed is fixed.

## Limits
Simulated data only, and one form of non-constant variance. A version of the Breusch-Pagan test that includes squared predictors (White's test) should catch it, which I would like to check next.
