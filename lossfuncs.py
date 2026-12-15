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

