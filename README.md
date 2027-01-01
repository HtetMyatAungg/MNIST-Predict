# MNIST-Prediction

A small CNN that recognises handwritten digits from 0 to 9. I'm building it into a web app where you draw a digit and the model predicts it. The model is trained; the app is in progress.

## Results

- Test accuracy: about 97.5% on 10,000 unseen images
- Parameters: 20,490
- Training: 1 epoch (938 batches, batch size 64)
- Time: about 16 seconds to train and test on a laptop CPU

## Loss curve

![Training loss per batch](Loss.png)

The loss starts near 2.3, which is what random guessing between 10 digits gives, and settles around 0.1.

## Model

Conv (16) -> ReLU -> Max Pool -> Conv (32) -> ReLU -> Max Pool -> Flatten -> Linear (10)

## Input format

- Shape: `1, 28, 28` (channel, height, width)
- Pixel values: 0 to 1
- Light digit on a dark background

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py # Training CNN model on MNIST dataset, and saving the model weights.
python predict.py # Used to check if the output from the trained model is correct
python export.py # Export trained model to ONNX format
python compare_onnx # To check the scores between both pytorch and onnx models are close
```

`train.py` downloads MNIST, trains the model and saves it to `model.pt`. `predict.py` loads it and predicts one test image. `export.py` loads the model and exports it to `model.onnx` format.

## What I learned

- **Code can run and still be wrong.** I expected 938 batches but got 60000. There was no error: I was measuring the dataset instead of the data loader. Now I guess the answer before I run something.
- **Bugs can hide until the data is used.** I forgot the tensor transform, but counting batches still worked. It only crashed when the loader fetched its first images.
- **Most tensor operations return a new tensor.** My first `forward` didn't save each layer's output, so every result was thrown away.
- **ONNX (Open Neural Network Exchange) is used for deploying models to production using different format.** My first export had an error, and I had to check if onnx and onnxscript was installed properly, and found onnxscript version was old and did not export with dynamo.
- **ONNX runtime is used to prove onnx export didn't change the model** It doesn't measure the accuracy of the models, it measures how the scores difference between each models.

## Next

- [x] Export to ONNX
- [ ] Prediction API
- [ ] Drawing web app
- [ ] Docker and deployment