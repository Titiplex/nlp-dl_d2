# trainer.py
# -*- coding: utf-8 -*-
import argparse
import os

import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, logging

from data_sst2 import DataPrecessForSentence
from models.models import BertFineTuneModel, BertPrefixTuneModel
from utils import train, validate


# -----------------------------
# Checkpoint I/O (recommended)
# -----------------------------
def save_best_checkpoints(
        target_dir: str,
        epoch: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        best_score: float,
        epochs_count: list,
        train_losses: list,
        train_accuracies: list,
        valid_losses: list,
        valid_accuracies: list,
        valid_aucs: list,
):
    """
    Save TWO files:
      1) best_resume.pt  -> full training state (epoch/optimizer/curves); for resuming training
      2) best_weights.pt -> pure model weights (state_dict); for evaluation/inference (safe with weights_only=True)
    """
    os.makedirs(target_dir, exist_ok=True)

    # Full training resume checkpoint (may require pickle; only load if you trust the file)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_score": best_score,
            "epochs_count": epochs_count,
            "train_losses": train_losses,
            "train_accuracy": train_accuracies,
            "valid_losses": valid_losses,
            "valid_accuracy": valid_accuracies,
            "valid_auc": valid_aucs,
        },
        os.path.join(target_dir, "best_resume.pt"),
    )

    # Weights-only checkpoint for eval/inference (robust under PyTorch 2.6+)
    torch.save(model.state_dict(), os.path.join(target_dir, "best_weights.pt"))


def load_resume_checkpoint(checkpoint_path: str, device: torch.device):
    """
    Load full training state. This uses weights_only=False on purpose.
    Only do this if the checkpoint is from a trusted source (e.g., you created it).
    """
    return torch.load(checkpoint_path, map_location=device, weights_only=False)


def load_weights_checkpoint(weights_path: str, device: torch.device):
    """
    Load weights-only state_dict. Safe path under PyTorch 2.6+ (weights_only=True).
    """
    return torch.load(weights_path, map_location=device, weights_only=True)


def model_train_validate_test(
        train_df,
        dev_df,
        test_df,
        target_dir,
        max_seq_len=100,
        epochs=3,
        batch_size=32,
        lr=2e-5,
        prefix_len=50,
        scheduler_patience=1,
        early_stopping_patience=1,
        max_grad_norm=10.0,
        if_save_model=True,
        checkpoint=None,
        mode="finetune",
):
    """
    Parameters
    ----------
    train_df : pandas dataframe of train set.
    dev_df : pandas dataframe of dev set.
    test_df : pandas dataframe of test set.
    target_dir : the path where you want to save model.
    max_seq_len: the max truncated length.
    epochs : the default is 3.
    batch_size : the default is 32.
    lr : learning rate, the default is 2e-05.
    prefix_len: length of prefix in prefix-tuning. the default is 50.
    scheduler_patience : the default is 1.
    early_stopping_patience: the default is 1
    max_grad_norm : the default is 10.0.
    if_save_model: if save the trained model to the target dir.
    checkpoint : path to resume checkpoint (best_resume.pt).
    mode: 'finetune' or 'prefixtune'.
    """

    assert mode in ["finetune", "prefixtune"], "Invalid mode"

    if mode == "finetune":
        model = BertFineTuneModel()
    else:
        model = BertPrefixTuneModel(prefix_len=prefix_len)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    print(20 * "=", " Preparing for training ", 20 * "=")
    os.makedirs(target_dir, exist_ok=True)

    # -------------------- Data loading --------------------------------------#
    print("\t* Loading training data...")
    train_data = DataPrecessForSentence(tokenizer, train_df, max_seq_len=max_seq_len)
    train_loader = DataLoader(train_data, shuffle=True, batch_size=batch_size)

    print("\t* Loading validation data...")
    dev_data = DataPrecessForSentence(tokenizer, dev_df, max_seq_len=max_seq_len)
    dev_loader = DataLoader(dev_data, shuffle=True, batch_size=batch_size)

    print("\t* Loading test data...")
    test_data = DataPrecessForSentence(tokenizer, test_df, max_seq_len=max_seq_len)
    test_loader = DataLoader(test_data, shuffle=False, batch_size=batch_size)

    # -------------------- Model definition ----------------------------------#
    print("\t* Building model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # -------------------- Preparation for training --------------------------#
    param_optimizer = list(model.named_parameters())
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.85, patience=scheduler_patience
    )

    best_score = 0.0
    start_epoch = 1

    # Data for loss curves plot
    epochs_count = []
    train_losses = []
    train_accuracies = []
    valid_losses = []
    valid_accuracies = []
    valid_aucs = []

    # -------------------- Resume training -----------------------------------#
    # Recommended: checkpoint should be the full resume file (best_resume.pt)
    if checkpoint:
        ckpt = load_resume_checkpoint(checkpoint, device=device)
        start_epoch = ckpt["epoch"] + 1
        best_score = ckpt["best_score"]
        print(f"\t* Training will continue on existing model from epoch {start_epoch}...")

        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])

        # Restore curves (be tolerant if keys differ)
        epochs_count = ckpt.get("epochs_count", [])
        train_losses = ckpt.get("train_losses", [])
        train_accuracies = ckpt.get("train_accuracy", [])
        valid_losses = ckpt.get("valid_losses", [])
        valid_accuracies = ckpt.get("valid_accuracy", [])
        valid_aucs = ckpt.get("valid_auc", [])

    # Compute loss and accuracy before starting (or resuming) training.
    _, valid_loss, valid_accuracy, auc, _ = validate(model, dev_loader)
    print(
        "\n* Validation loss before training: {:.4f}, accuracy: {:.4f}%, auc: {:.4f}".format(
            valid_loss, (valid_accuracy * 100), auc
        )
    )

    # -------------------- Training epochs -----------------------------------#
    print("\n", 20 * "=", f"Training bert model on device: {device}", 20 * "=")
    patience_counter = 0

    for epoch in range(start_epoch, epochs + 1):
        epochs_count.append(epoch)

        print(f"* Training epoch {epoch}:")
        epoch_time, epoch_loss, epoch_accuracy = train(
            model, train_loader, optimizer, epoch, max_grad_norm
        )
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)
        print(
            "-> Training time: {:.4f}s, loss = {:.4f}, accuracy: {:.4f}%".format(
                epoch_time, epoch_loss, (epoch_accuracy * 100)
            )
        )

        print(f"* Validation for epoch {epoch}:")
        epoch_time, epoch_loss, epoch_accuracy, epoch_auc, _ = validate(model, dev_loader)
        valid_losses.append(epoch_loss)
        valid_accuracies.append(epoch_accuracy)
        valid_aucs.append(epoch_auc)
        print(
            "-> Valid. time: {:.4f}s, loss: {:.4f}, accuracy: {:.4f}%, auc: {:.4f}".format(
                epoch_time, epoch_loss, (epoch_accuracy * 100), epoch_auc
            )
        )

        # Update LR
        scheduler.step(epoch_accuracy)

        # Early stopping on validation accuracy
        if epoch_accuracy < best_score:
            patience_counter += 1
        else:
            best_score = epoch_accuracy
            patience_counter = 0
            if if_save_model:
                save_best_checkpoints(
                    target_dir=target_dir,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    best_score=best_score,
                    epochs_count=epochs_count,
                    train_losses=train_losses,
                    train_accuracies=train_accuracies,
                    valid_losses=valid_losses,
                    valid_accuracies=valid_accuracies,
                    valid_aucs=valid_aucs,
                )
                print("save model succesfully!\n")

        if patience_counter >= early_stopping_patience:
            print("-> Early stopping: patience limit reached, stopping...")
            break

    # -------------------- Test using weights-only checkpoint ----------------#
    # This avoids the PyTorch 2.6+ pickle/safe-unpickler issues entirely.
    best_weights_path = os.path.join(target_dir, "best_weights.pt")
    if not os.path.exists(best_weights_path):
        raise FileNotFoundError(
            f"Missing {best_weights_path}. If you disabled saving, set if_save_model=True."
        )

    best_sd = load_weights_checkpoint(best_weights_path, device=device)
    model.load_state_dict(best_sd)

    print("* Test for the best model (weights-only checkpoint):")
    _, _, test_accuracy, _, all_prob = validate(model, test_loader)
    print("Test accuracy: {:.4f}\n".format(test_accuracy))

    test_prediction = pd.DataFrame({"prob_1": all_prob})
    test_prediction["prob_0"] = 1 - test_prediction["prob_1"]
    test_prediction["prediction"] = test_prediction.apply(
        lambda x: 0 if (x["prob_0"] > x["prob_1"]) else 1, axis=1
    )
    test_prediction = test_prediction[["prob_0", "prob_1", "prediction"]]
    test_prediction.to_csv(os.path.join(target_dir, "test_prediction.csv"), index=False)


if __name__ == "__main__":
    logging.set_verbosity_error()
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_seq_len", type=int, default=100, help="the max truncated length.")
    parser.add_argument("--epochs", type=int, default=3, help="training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size.")
    parser.add_argument("--lr", type=float, default=2e-5, help="learning rate.")
    parser.add_argument("--prefix_len", type=int, default=50, help="prefix length in prefix-tuning.")
    parser.add_argument("--scheduler_patience", type=int, default=1, help="scheduler patience.")
    parser.add_argument("--early_stopping_patience", type=int, default=1, help="early stop patience.")
    parser.add_argument("--mode", type=str, default="prefixtune", help="mode in either finetune or prefixtune")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="path to resume checkpoint (best_resume.pt). Only load if trusted.",
    )
    args = vars(parser.parse_args())

    data_path = "./data/"
    train_df = pd.read_csv(os.path.join(data_path, "train.tsv"), sep="\t", header=None, names=["similarity", "s1"])
    dev_df = pd.read_csv(os.path.join(data_path, "dev.tsv"), sep="\t", header=None, names=["similarity", "s1"])
    test_df = pd.read_csv(os.path.join(data_path, "test.tsv"), sep="\t", header=None, names=["similarity", "s1"])

    target_dir = f'./output/Bert/{args["mode"]}'
    model_train_validate_test(
        train_df, dev_df, test_df, target_dir,
        max_seq_len=args["max_seq_len"],
        epochs=args["epochs"],
        batch_size=args["batch_size"],
        lr=args["lr"],
        prefix_len=args["prefix_len"],
        scheduler_patience=args["scheduler_patience"],
        early_stopping_patience=args["early_stopping_patience"],
        mode=args["mode"],
        checkpoint=args["checkpoint"],
    )
