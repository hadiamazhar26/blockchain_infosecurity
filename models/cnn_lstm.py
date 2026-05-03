import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

class CNN_LSTM_Net(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(CNN_LSTM_Net, self).__init__()
        # 1D CNN to extract spatial features from the 1D input array
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        
        # LSTM to capture temporal dependencies
        # After max pool, sequence length is input_dim // 2
        lstm_input_size = 16 # channels
        self.lstm = nn.LSTM(input_size=lstm_input_size, hidden_size=32, batch_first=True)
        
        # Fully connected layers
        self.fc1 = nn.Linear(32 * (input_dim // 2), 64)
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, input_dim) -> reshape to (batch_size, channels, sequence_length)
        x = x.unsqueeze(1)
        
        # CNN
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        
        # Prepare for LSTM: (batch_size, sequence_length, channels)
        x = x.permute(0, 2, 1)
        
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Flatten
        x = lstm_out.reshape(lstm_out.size(0), -1)
        
        # Dense
        x = self.relu(self.fc1(x))
        out = self.fc2(x)
        return out

class CNN_LSTM_Classifier:
    def __init__(self, input_dim, num_classes, lr=0.01, epochs=10, batch_size=64):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CNN_LSTM_Net(input_dim, num_classes).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        if X_val is not None and y_val is not None:
            X_val_t = torch.tensor(X_val, dtype=torch.float32).to(self.device)
            y_val_t = torch.tensor(y_val, dtype=torch.long).to(self.device)

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0
            correct = 0
            total = 0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += y_batch.size(0)
                correct += (predicted == y_batch).sum().item()
                
            self.history['train_loss'].append(epoch_loss / len(train_loader))
            self.history['train_acc'].append(correct / total)
            
            if X_val is not None and y_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_t)
                    val_loss = self.criterion(val_outputs, y_val_t).item()
                    _, val_pred = torch.max(val_outputs.data, 1)
                    val_acc = (val_pred == y_val_t).sum().item() / len(y_val_t)
                    
                    self.history['val_loss'].append(val_loss)
                    self.history['val_acc'].append(val_acc)
        return self.history

    def predict(self, X):
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_t)
            _, predicted = torch.max(outputs.data, 1)
        return predicted.cpu().numpy()

    def predict_proba(self, X):
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_t)
            probs = torch.softmax(outputs, dim=1)
        return probs.cpu().numpy()

    def get_weights(self):
        return {k: v.cpu() for k, v in self.model.state_dict().items()}

    def set_weights(self, state_dict):
        self.model.load_state_dict({k: v.to(self.device) for k, v in state_dict.items()})
