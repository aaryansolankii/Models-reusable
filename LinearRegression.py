import numpy as np

class LinearRegression:
    
    def __init__(self, check_assumptions=True, stop_on_violation=True):
        self.check_assumptions = check_assumptions
        self.stop_on_violation = stop_on_violation
        self.beta = None
        self.fitted = False
        
    # FIT MODEL
    
    def fit(self, X, y):
        
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).reshape(-1,1)
        
        # Add intercept
        X = self._add_intercept(X)
        
        # Estimate coefficients
        XtX = X.T @ X
        
        # Check invertibility
        if np.linalg.det(XtX) == 0:
            raise Exception("Matrix not invertible → perfect multicollinearity exists")
        
        self.beta = np.linalg.inv(XtX) @ X.T @ y
        
        self.X = X
        self.y = y
        
        self.y_hat = X @ self.beta
        self.residuals = y - self.y_hat
        
        if self.check_assumptions:
            self._check_all_assumptions()
        
        self.fitted = True
        
        print("\nModel successfully fitted.\n")
        
        self._interpret_coefficients()
        
        return self
    
    
    # PREDICT
    
    def predict(self, X):
        
        if not self.fitted:
            raise Exception("Fit model first")
        
        X = np.array(X, dtype=float)
        X = self._add_intercept(X)
        
        return X @ self.beta
    
    
    # ADD INTERCEPT
    
    def _add_intercept(self, X):
        return np.column_stack([np.ones(X.shape[0]), X])
    
    
    # ASSUMPTION CHECKS
    
    def _check_all_assumptions(self):
        
        print("\nChecking assumptions...\n")
        
        self._check_multicollinearity()
        self._check_autocorrelation()
        self._check_homoscedasticity()
        self._check_normality()
    
    
    # MULTICOLLINEARITY (VIF)
    
    def _check_multicollinearity(self):
        
        X = self.X[:,1:]
        
        vif = []
        
        for i in range(X.shape[1]):
            
            Xi = X[:,i]
            X_other = np.delete(X, i, axis=1)
            
            if X_other.shape[1] == 0:
                vif.append(1)
                continue
            
            beta = np.linalg.inv(X_other.T @ X_other) @ X_other.T @ Xi
            
            Xi_hat = X_other @ beta
            
            r2 = self._r2(Xi, Xi_hat)
            
            vif_val = 1 / (1 - r2)
            
            vif.append(vif_val)
        
        vif = np.array(vif)
        
        print("VIF:", vif)
        
        if np.any(vif > 10):
            self._violation("Severe multicollinearity detected")
    
    
    # AUTOCORRELATION (Durbin Watson)
    
    def _check_autocorrelation(self):
        
        e = self.residuals.flatten()
        
        num = np.sum((e[1:] - e[:-1])**2)
        den = np.sum(e**2)
        
        dw = num / den
        
        print("Durbin Watson:", dw)
        
        if dw < 1.5 or dw > 2.5:
            self._violation("Autocorrelation detected")
    
    
    # HOMOSCEDASTICITY
    
    def _check_homoscedasticity(self):
        
        e = self.residuals.flatten()
        y_hat = self.y_hat.flatten()
        
        corr = np.corrcoef(np.abs(e), y_hat)[0,1]
        
        print("Residual vs fitted correlation:", corr)
        
        if abs(corr) > 0.5:
            self._violation("Heteroscedasticity detected")
    
    
    # NORMALITY (Jarque Bera)
    
    def _check_normality(self):
        
        e = self.residuals.flatten()
        
        n = len(e)
        
        skew = np.mean(((e - np.mean(e))/np.std(e))**3)
        kurt = np.mean(((e - np.mean(e))/np.std(e))**4)
        
        jb = (n/6)*(skew**2 + (1/4)*(kurt-3)**2)
        
        print("Jarque Bera:", jb)
        
        if jb > 6:
            self._violation("Residuals not normal")
    
    
    # R2
    
    def _r2(self, y, y_hat):
        
        ssr = np.sum((y - y_hat)**2)
        sst = np.sum((y - np.mean(y))**2)
        
        return 1 - ssr/sst
    
    
    # VIOLATION HANDLER
    
    def _violation(self, message):
        
        print("\nWARNING:", message)
        
        if self.stop_on_violation:
            raise Exception("Stopping due to assumption violation")
    
    
    # INTERPRETATION
    
    def _interpret_coefficients(self):
        
        print("\nModel Interpretation:\n")
        
        print(f"Intercept: {self.beta[0][0]:.4f}")
        
        for i in range(1, len(self.beta)):
            
            print(f"Feature {i}: increase of 1 unit → y changes by {self.beta[i][0]:.4f}")
        
        r2 = self._r2(self.y, self.y_hat)
        
        print(f"\nR²: {r2:.4f}")
