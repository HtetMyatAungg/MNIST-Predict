import torchvision
import matplotlib.pyplot as plt

def get_mnist_dataset(train=True, transform=None):
    return torchvision.datasets.MNIST(root='./data', train=train, download=True, transform=transform)

if __name__ == "__main__":
    length = get_mnist_dataset(train=True, transform=torchvision.transforms.ToTensor()).data.shape[0]
    print(f"Length of MNIST dataset: {length}")

    image, label = get_mnist_dataset(train=True, transform=torchvision.transforms.ToTensor())[0]

    print(f"First image shape: {image.shape}")
    print(f"First label: {label}")

    plt.imshow(image.squeeze(), cmap='gray')
    plt.title(f"Label: {label}")
    plt.axis('off')
    plt.savefig('mnist_sample.png')  # Save the figure as a PNG file
