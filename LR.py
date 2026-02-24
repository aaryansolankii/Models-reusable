import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import shapiro
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
import statsmodels.api as sm


class LinearRegressionAssumptionChecked:
    
    def __init__(self):
        self.model = None
        self.results = None
        
    # ============================
    # 1. CHECK MULTICOLLINEARITY
    # ============================
    
    def check_multicollinearity(self, X):
        
        vif_data = pd.DataFrame()
        vif_data["Feature"] = X.columns
        vif_data["VIF"] = [
            variance_inflation_factor(X.values, i)
            for i in range(X.shape[1])
        ]
        
        print("\nMulticollinearity Check (VIF):")
        print(vif_data)
        
        if vif_data["VIF"].max() > 10:
            raise Exception("Severe multicollinearity detected. Fix before fitting model.")
    
    
    # ============================
    # 2. CHECK OUTLIERS BEFORE FIT
    # ============================
    
    def check_outliers(self, X):
        
        z_scores = np.abs((X - X.mean()) / X.std())
        
        if (z_scores > 3).any().any():
            print("\nWarning: Potential outliers detected (Z-score > 3)")
    
    
    # ============================
    # 3. CHECK LINEARITY BEFORE FIT
    # ============================
    
    def check_linearity(self, X, y):
        
        for col in X.columns:
            
            plt.figure()
            plt.scatter(X[col], y)
            plt.title(f"{col} vs Target")
            plt.xlabel(col)
            plt.ylabel("Target")
            plt.show()
    
    
    # ============================
    # 4. FIT MODEL
    # ============================
    
    def fit(self, X, y):
        
        X_const = sm.add_constant(X)
        
        self.model = sm.OLS(y, X_const)
        self.results = self.model.fit()
        
        print("\nModel Fit Successful.")
        print(self.results.summary())
        
        self.check_residual_assumptions(X_const, y)
    
    
    # ============================
    # 5. CHECK RESIDUAL ASSUMPTIONS
    # ============================
    
    def check_residual_assumptions(self, X_const, y):
        
        residuals = self.results.resid
        predicted = self.results.predict(X_const)
        
        
        # Residual vs Predicted plot
        
        plt.figure()
        plt.scatter(predicted, residuals)
        plt.axhline(0)
        plt.title("Residual vs Predicted")
        plt.xlabel("Predicted")
        plt.ylabel("Residual")
        plt.show()
        
        
        # Histogram
        
        plt.figure()
        sns.histplot(residuals, kde=True)
        plt.title("Residual Histogram")
        plt.show()
        
        
        # QQ plot
        
        sm.qqplot(residuals, line='45')
        plt.title("QQ Plot")
        plt.show()
        
        
        # Normality test
        
        stat, p = shapiro(residuals)
        
        print("\nShapiro-Wilk Test:")
        print("p-value:", p)
        
        if p < 0.05:
            print("Residuals NOT normal")
        else:
            print("Residuals normal")
        
        
        # Homoscedasticity
        
        bp_test = het_breuschpagan(residuals, X_const)
        
        print("\nBreusch-Pagan Test p-value:", bp_test[1])
        
        if bp_test[1] < 0.05:
            print("Heteroscedasticity detected")
        else:
            print("Homoscedasticity satisfied")
        
        
        # Independence
        
        dw = durbin_watson(residuals)
        
        print("\nDurbin Watson:", dw)
        
        if dw < 1.5 or dw > 2.5:
            print("Autocorrelation detected")
        else:
            print("No autocorrelation")
    
    
    # ============================
    # FULL PIPELINE
    # ============================
    
    def run(self, X, y):
        
        print("Checking assumptions BEFORE fitting...")
        
        self.check_multicollinearity(X)
        self.check_outliers(X)
        self.check_linearity(X, y)
        
        print("\nFitting model...")
        
        self.fit(X, y)
