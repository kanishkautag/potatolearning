from lossfuncs import CrossEntropyLoss

def main():
    
    y_true = [1, 0, 0, 1]
    y_pred = [0.9, 0.1, 0.9, 0.5]
    # so 1st is good so less loss, 2nd is good asw, 3rd is bad so more loss, 4th is moderate
    for i in range(len(y_true)):
        print("y_true: ",y_true[i]," y_pred: ",y_pred[i])
        loss=CrossEntropyLoss(y_true[i], y_pred[i])
        print(loss.loss())

if __name__ == "__main__":
    main()
