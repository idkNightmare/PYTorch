import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time
from lab1_data import train_loader, test_loader  # Імпортуємо дані з першого файлу


class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# Створюємо екземпляр (об'єкт) моделі
model = SimpleNet()

criterion = nn.CrossEntropyLoss()

# Виправлено lr з 0.9 на 0.001, щоб мережа нормально навчалась
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 5
start_time = time.time()  # Засікаємо час початку навчання

for epoch in range(num_epochs):
    print(f"Епоха {epoch + 1}/{num_epochs}")
    
    model.train()
    
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # Виводимо точність на навчанні після кожної епохи
    train_acc = 100 * correct / total
    print(f"Точність на навчанні: {train_acc:.2f}%")

# Виводимо загальний час навчання
elapsed_time = time.time() - start_time
print(f"Навчання зайняло часу: {elapsed_time:.2f} сек.")

# Логіка для тестових даних
model.eval()
correct = 0  # Обов'язково обнуляємо лічильники перед тестом
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Виводимо точність моделі на тестових даних у відсотках
test_acc = 100 * correct / total
print(f"Точність моделі на тестових даних: {test_acc:.2f}%")

# Зберігаємо модель у файл 'mnist_model.pth'
torch.save(model.state_dict(), 'mnist_model.pth')
print("Модель успішно збережено у файл 'mnist_model.pth'")
