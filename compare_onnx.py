import onnxruntime
import torch
from model import MNIST_model
from mnist import get_mnist_dataset
from torchvision import transforms
import numpy


ptmodel = MNIST_model()
ptmodel.eval()
ptmodel.load_state_dict(torch.load("model.pt"))
onnxsession = onnxruntime.InferenceSession("model.onnx")

worst = 0
dpass = 0

data = get_mnist_dataset(train=False, transform=transforms.ToTensor())
for i in range(0, 100):
    image, label = data[i]
    image = image.unsqueeze(0)
    score = ptmodel(image)
    score = torch.Tensor.detach(score)
    score = torch.Tensor.numpy(score)

    image = torch.Tensor.numpy(image)
    outputs = onnxsession.run(None, {"x": image})
    results = outputs - score
    resultabs = numpy.abs(results)
    resultmax = numpy.max(resultabs)
    resulta = numpy.allclose(outputs, score, atol=0.0001)
    if resultmax > worst:
        worst = resultmax
    if resulta == True:
        dpass += 1
print(worst)
print(dpass)