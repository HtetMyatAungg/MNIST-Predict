from model import MNIST_model
import torch

model = MNIST_model()
model.eval()
model.load_state_dict(torch.load("model.pt"))

data = torch.randn(1,1, 28, 28)
onnx_export = torch.onnx.export(model, data, dynamo=True)
onnx_export.save("model.onnx")