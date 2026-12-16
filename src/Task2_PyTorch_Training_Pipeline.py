from pathlib import Path
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data"
REPORTS = BASE / "reports"
MODELS = REPORTS / "saved_models"
OUT = REPORTS / "figures"

DATA.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


class CsvDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.as_tensor(
            features, dtype=torch.float32
        )
        self.labels = torch.as_tensor(
            labels, dtype=torch.float32
        )
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, index):
        return self.features[index], self.labels[index]


class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(32, 1)

        )

    def forward(self, x):
        return self.network(x).squeeze(1)


def main():
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df.to_csv(DATA / "Task_2_breast_cancer.csv", index=False)
    print("Dataset shape:", df.shape)
    X = df.drop(columns="target").to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=SEED,
        stratify=y_temp
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))


    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)


    train_loader = DataLoader(
        CsvDataset(X_train, y_train),
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        CsvDataset(X_val, y_val),
        batch_size=32,
        shuffle=False
    )

    test_loader = DataLoader(
        CsvDataset(X_test, y_test),
        batch_size=32,
        shuffle=False
    )


    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nUsing device:", device)

    model = MLP(X_train.shape[1]).to(device)
    print("\nParameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )


    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )


    best_acc = 0.0
    best_state = None
    best_epoch = 0

    patience = 7
    wait = 0

    train_losses = []
    val_accuracies = []

    print("\n")
    for epoch in range(1, 41):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(yb)
        train_loss = running / len(train_loader.dataset)


        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                pred = (
                    torch.sigmoid(model(xb)) >= 0.5
                ).float()

                correct += (pred == yb).sum().item()

                total += len(yb)


        val_acc = correct / total

        train_losses.append(train_loss)
        val_accuracies.append(val_acc)
        
        print(
            f"Epoch {epoch:02d}/40 | "
            f"train_loss={train_loss:.4f} | "
            f"val_accuracy={val_acc:.4f}"
        )


        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(
                model.state_dict()
            )
            best_epoch = epoch
            wait = 0

        else:
            wait += 1
            if wait >= patience:
                print(f"\nBest val_accuracy is {val_acc} at epoch {epoch}")
                break


    # =================================================
    # 7. SAVE BEST MODEL
    # =================================================

    model.load_state_dict(best_state)
    model_path = MODELS / "Task_2_best_model.pth"
    torch.save(
        {
            "model_state_dict": best_state,
            "input_dim": X_train.shape[1]
        },
        model_path
    )

    print("\nModel saved successfully")


    # =================================================
    # 8. MODEL EVALUATION
    # =================================================

    def accuracy(net, loader):
        net.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)

                pred = (
                    torch.sigmoid(net(xb)) >= 0.5
                ).float()

                correct += (pred == yb).sum().item()

                total += len(yb)

        return correct / total

    test_acc = accuracy(model, test_loader)


    # =================================================
    # 9. LOAD SAVED MODEL AND VERIFY
    # =================================================

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    reloaded = MLP(
        checkpoint["input_dim"]
    ).to(device)

    reloaded.load_state_dict(
        checkpoint["model_state_dict"]
    )

    reloaded.eval()

    reloaded_acc = accuracy(reloaded, test_loader)


    # =================================================
    # 10. LOGISTIC REGRESSION COMPARISON
    # =================================================

    lr = LogisticRegression(
        max_iter=2000,
        random_state=SEED
    )

    lr.fit(X_train, y_train)

    lr_acc = accuracy_score(
        y_test,
        lr.predict(X_test)
    )


    # =================================================
    # 11. PRINT FINAL RESULTS
    # =================================================

    print("\n========== FINAL RESULTS ==========")

    print(
        f"Best validation accuracy: {best_acc:.4f}"
    )

    print(
        f"Best epoch: {best_epoch}"
    )

    print(
        f"MLP test accuracy: {test_acc:.4f}"
    )

    print(
        f"Reloaded model accuracy: {reloaded_acc:.4f}"
    )

    print(
        f"Logistic Regression accuracy: {lr_acc:.4f}"
    )

    assert abs(test_acc - reloaded_acc) < 1e-12, (
        "Reloaded accuracy differs!"
    )


    # =================================================
    # 12. SAVE TRAINING LOSS GRAPH
    # =================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_losses,
        label="Training Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("MLP Training Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUT / "Task_2_training_loss.png",
        dpi=150
    )

    plt.close()


    # =================================================
    # 13. SAVE TRAINING HISTORY
    # =================================================

    history_df = pd.DataFrame({

        "epoch": range(1, len(train_losses) + 1),

        "train_loss": train_losses,

        "validation_accuracy": val_accuracies

    })

    history_df.to_csv(
        DATA / "Task_2_training_history.csv",
        index=False
    )


    # =================================================
    # 14. SAVE MODEL COMPARISON
    # =================================================

    comparison_df = pd.DataFrame([{

        "MLP_test_accuracy": test_acc,

        "reloaded_test_accuracy": reloaded_acc,

        "logistic_regression_test_accuracy": lr_acc,

        "best_validation_accuracy": best_acc,

        "best_epoch": best_epoch

    }])

    comparison_df.to_csv(
        DATA / "Task_2_model_comparison.csv",
        index=False
    )

if __name__ == "__main__":
    main()
