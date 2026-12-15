## Just implementing SGD and cross entropy loss function for now. Will add more optimizers and loss functions later.

import numpy as np

class LossFunction:
    def __init__(self,y_true, y_pred,function):
        self.y_true = y_true
        self.y_pred = y_pred
        self.function = function

    def loss(self):
        return self.function(self.y_true, self.y_pred)

class CrossEntropyLoss(LossFunction):
    def __init__(self, y_true, y_pred):
        super().__init__(y_true, y_pred, self.cross_entropy)

    def cross_entropy(self, y_true, y_pred):
        y_true=np.float64(y_true)
        y_pred=np.float64(y_pred)
        y_pred = np.clip(y_pred, 0.000001, 0.999999) 
        loss=-(y_true*np.log(y_pred)+(1-y_true)*np.log(1-y_pred))

        return np.mean(loss)

class RMSELoss(LossFunction):
    def __init__(self, y_true, y_pred):
        super().__init__(y_true, y_pred, self.rmse)

    def rmse(self, y_true, y_pred):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

class HuberLoss(LossFunction):
    def __init__(self, y_true, y_pred, delta=1.0):
        super().__init__(y_true, y_pred, self.huber)
        self.delta = delta

    def huber(self, y_true, y_pred):
        error = y_true - y_pred
        is_small_error = np.abs(error) <= self.delta
        squared_loss = 0.5 * error ** 2
        linear_loss = self.delta * (np.abs(error) - 0.5 * self.delta)
        return np.mean(np.where(is_small_error, squared_loss, linear_loss))