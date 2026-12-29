# MNIST-Prediction
This project is an interface that allows user to draw a number, and a CNN model label the drawing from 0 to 9.

## Results
- Test Accuracy: 97%
- Parameters: 
- epochs: 469 (60,000 train sample, batch per epoch = 64)

## Loss Figure
![loss_f](Loss.png)

Loss figure shows that the model is learning.

## Model
Convolution Layer1 -> ReLU -> Max Pool -> Convolution Layer2 -> ReLU -> Max Pool -> Linear

## How to run
Activate virtual python environment: `python .venv venv`

Install required packages: `pip install requirement.txt`

Run Train: `python train.py`

Run Predict: `python predict.py`

## What I learned
The MNIST data has to be transformed to a tensor.
Errors can occur without an error message, such as calling the wrong variable.

## Next
ONNX->API->web app->deployment