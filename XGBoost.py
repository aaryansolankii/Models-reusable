import numpy as np

# Tree Node

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


# XGBoost from scratch

class XGBoostNumpy:

    def __init__(self, n_estimators=10, learning_rate=0.1, max_depth=3, reg_lambda=1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.trees = []
        self.base_prediction = None


       # Gradient and Hessian (MSE)
   
    def compute_gradients(self, y, y_pred):

        gradient = y_pred - y
        hessian = np.ones_like(y)

        return gradient, hessian


    # Leaf value calculation
   
    def leaf_value(self, gradient, hessian):

        return -np.sum(gradient) / (np.sum(hessian) + self.reg_lambda)


     # Gain calculation
   
    def gain(self, G_left, H_left, G_right, H_right):

        G_total = G_left + G_right
        H_total = H_left + H_right

        gain = (
            (G_left**2) / (H_left + self.reg_lambda)
            + (G_right**2) / (H_right + self.reg_lambda)
            - (G_total**2) / (H_total + self.reg_lambda)
        )

        return gain


    # Find best split
    
    def find_best_split(self, X, gradient, hessian):

        best_gain = -np.inf
        best_feature = None
        best_threshold = None

        n_samples, n_features = X.shape

        for feature in range(n_features):

            values = np.unique(X[:, feature])

            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:

                left_mask = X[:, feature] < threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                G_left = np.sum(gradient[left_mask])
                H_left = np.sum(hessian[left_mask])

                G_right = np.sum(gradient[right_mask])
                H_right = np.sum(hessian[right_mask])

                gain = self.gain(G_left, H_left, G_right, H_right)

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold


    # =========================
    # Build tree recursively
    # =========================

    def build_tree(self, X, gradient, hessian, depth):

        if depth >= self.max_depth:
            value = self.leaf_value(gradient, hessian)
            return Node(value=value)

        feature, threshold = self.find_best_split(X, gradient, hessian)

        if feature is None:
            value = self.leaf_value(gradient, hessian)
            return Node(value=value)

        left_mask = X[:, feature] < threshold
        right_mask = ~left_mask

        left = self.build_tree(X[left_mask], gradient[left_mask], hessian[left_mask], depth + 1)
        right = self.build_tree(X[right_mask], gradient[right_mask], hessian[right_mask], depth + 1)

        return Node(feature, threshold, left, right)


    # Predict single tree
    
    def predict_tree(self, node, X):

        if node.value is not None:
            return np.full(X.shape[0], node.value)

        left_mask = X[:, node.feature] < node.threshold
        right_mask = ~left_mask

        prediction = np.zeros(X.shape[0])

        prediction[left_mask] = self.predict_tree(node.left, X[left_mask])
        prediction[right_mask] = self.predict_tree(node.right, X[right_mask])

        return prediction


    # Fit model
    
    def fit(self, X, y):

        self.base_prediction = np.mean(y)

        y_pred = np.full(y.shape, self.base_prediction)

        for _ in range(self.n_estimators):

            gradient, hessian = self.compute_gradients(y, y_pred)

            tree = self.build_tree(X, gradient, hessian, depth=0)

            update = self.predict_tree(tree, X)

            y_pred += self.learning_rate * update

            self.trees.append(tree)


    # Predict
   
    def predict(self, X):

        y_pred = np.full(X.shape[0], self.base_prediction)

        for tree in self.trees:

            y_pred += self.learning_rate * self.predict_tree(tree, X)

        return y_pred
