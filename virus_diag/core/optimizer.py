class GradientDescent:
    """Descente de gradient : param = param - lr * gradient."""

    def __init__(self, lr=0.1):
        self.lr = lr

    def update(self, param, grad):
        return param - self.lr * grad
