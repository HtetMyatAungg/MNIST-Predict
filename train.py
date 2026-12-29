from mnist import get_mnist_dataset
from model import MNIST_model
from torch.utils.data import DataLoader
from torchvision import transforms
import torch
import matplotlib.pyplot as plt

train_dataset = get_mnist_dataset(train=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
model = MNIST_model()
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
losses = []
for images, labels in train_loader:
    optimizer.zero_grad()
    scores = model(images)
    loss = loss_fn(scores, labels)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

plt.plot(losses)
plt.xlabel("Batch")
plt.ylabel("Loss")
plt.savefig("Loss Figure")