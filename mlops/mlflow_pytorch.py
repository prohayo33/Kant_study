import mlflow
import mlflow.pytorch
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# 1. 공통 설정
SEED = 42
EPOCHS = 10

mlflow.set_tracking_uri(
    "http://127.0.0.1:5000"
)

mlflow.set_experiment("digits_pytorch")


# 2. 데이터 준비
digits = load_digits()

X = torch.tensor(
    digits.images / 16.0,
    dtype=torch.float32
)

y = torch.tensor(
    digits.target,
    dtype=torch.long
)

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=SEED,
    stratify=y
)


# 3. Learning Rate별 실험
for lr in [0.001, 0.01]:

    torch.manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    loss_fn = nn.CrossEntropyLoss()

    with mlflow.start_run(
        run_name=f"MLP_lr_{lr}"
    ):

        # 4. Parameter 기록
        mlflow.log_params({
            "model": "MLP",
            "learning_rate": lr,
            "epochs": EPOCHS,
            "batch_size": 64
        })

        # 5. Epoch별 학습
        for epoch in range(1, EPOCHS + 1):

            model.train()
            total_loss = 0.0

            for images, labels in loader:

                optimizer.zero_grad()

                logits = model(images)
                loss = loss_fn(logits, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(labels)

            train_loss = total_loss / len(X_train)

            # 6. Validation 평가
            model.eval()

            with torch.inference_mode():
                val_logits = model(X_val)
                val_pred = val_logits.argmax(dim=1)

            accuracy = float(
                accuracy_score(
                    y_val.numpy(),
                    val_pred.numpy()
                )
            )

            f1 = float(
                f1_score(
                    y_val.numpy(),
                    val_pred.numpy(),
                    average="macro"
                )
            )

            # 7. Epoch별 Metric 기록
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_accuracy": accuracy,
                "val_f1_macro": f1
            }, step=epoch)

        # 8. 모델 저장
        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=X_train[:2].numpy(),
            serialization_format="pickle"
        )

        print(
            f"LR={lr}, val_f1_macro={f1:.4f}"
        )