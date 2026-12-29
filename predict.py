from model import MNIST_model
from mnist import get_mnist_dataset
from torchvision import transforms
import torch

model = MNIST_model()
model.eval()
model.load_state_dict(torch.load("model.pt"))

data = get_mnist_dataset(train=False, transform=transforms.ToTensor())[0]
image, label = data
image = image.unsqueeze(0)
score = model(image)
prediction = score.argmax(dim=1)

print(prediction.item())
print(label)
