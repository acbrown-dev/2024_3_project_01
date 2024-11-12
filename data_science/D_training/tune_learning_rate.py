import optuna
from data_science.D_training.training import train, validate, EarlyStopping
from data_science.D_training.models_of_interest import FPNTumourSegmentation
from data_science.D_training.datasets import TumourSegmentationDataset, split_procedure
from tqdm import tqdm
from torch import nn, optim
import mlflow
import sys
from torch.utils.data import DataLoader

def tune_learning_rate_objective(trial : optuna.Trial, model, train_loader, val_loader, num_epochs=10):
    with mlflow.start_run():
        learning_rate = trial.suggest_float("learning_rate", 1e-6, 1e-1, log=True)
        # log model name
        mlflow.log_param("model_name", model.__class__.__name__)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("num_epochs", num_epochs)
        model = model.cuda()
        criterion = nn.BCELoss()
        mlflow.log_param("criterion", criterion.__class__.__name__)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        mlflow.log_param("optimizer", optimizer.__class__.__name__)



        early_stopping = EarlyStopping(patience=5,delta=0)
        best_val_loss = float('inf')
        best_accuracy = 0

        for epoch in tqdm(range(num_epochs)):
            train(model, train_loader, criterion, optimizer, device='cuda')
            val_loss, val_accuracy = validate(model, val_loader, criterion, device='cuda')
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_accuracy = val_accuracy #accuracy for best val loss recorded, not necessarily the best accuracy
            early_stopping(val_loss)
            if early_stopping.early_stop:
                break
        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("best_val_accuracy", best_accuracy)
        return early_stopping.best_score


if __name__ == "__main__":
    if len(sys.argv) != 9:
        print("Usage: python tune_learning_rate.py model_name dataset_dir train_size val_size test_size random_seed n_trials num_epochs")
        sys.exit(1)
    model_name = sys.argv[1]
    dataset_dir = sys.argv[2]
    train_size = float(sys.argv[3])
    val_size = float(sys.argv[4])
    test_size = float(sys.argv[5])
    random_seed = int(sys.argv[6])
    n_trials = int(sys.argv[7])
    num_epochs = int(sys.argv[8])

    dataset = TumourSegmentationDataset(dataset_dir)
    train_dataset, val_dataset, test_dataset = split_procedure(dataset, train_size=train_size, val_size=val_size, test_size=test_size, random_seed=random_seed)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

    if model_name == "FPNTumourSegmentation":
        model = FPNTumourSegmentation()

    mlflow.set_experiment(f'{model_name}_learning_rate_tuning')
    study = optuna.create_study(direction="minimize",)
    study.optimize(lambda trial: tune_learning_rate_objective(trial, model, train_loader, val_loader,num_epochs=num_epochs), n_trials=n_trials)




    #python tune_learning_rate.py FPNTumourSegmentation C:\Users\alexc\Desktop\breast_cancer_data\preprocessed 0.7 0.15 0.15 42 10