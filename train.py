from mnist import get_mnist_dataset
import model
from torch.utils.data import DataLoader
from torchvision import transforms

train_dataset = get_mnist_dataset(train=True, transform=transforms.ToTensor())
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
for images, labels in train_loader:
    print(images.shape)
    print(labels.shape)
    break