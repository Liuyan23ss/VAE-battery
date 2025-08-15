#!/usr/bin/env python
# coding: utf-8

import os
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torch.optim import Adam
import torchmetrics.functional as metrics  # for SSIM

# === Dataset ===
class CustomImageDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.img_files = [f for f in os.listdir(img_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        self.transform = transform

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, 0  # Dummy label

# === Encoder ===
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Encoder, self).__init__()
        self.FC_input = nn.Linear(input_dim, hidden_dim)
        self.FC_input2 = nn.Linear(hidden_dim, hidden_dim)
        self.FC_mean = nn.Linear(hidden_dim, latent_dim)
        self.FC_var = nn.Linear(hidden_dim, latent_dim)
        self.LeakyReLU = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        h = self.LeakyReLU(self.FC_input(x))
        h = self.LeakyReLU(self.FC_input2(h))
        return self.FC_mean(h), self.FC_var(h)

# === Decoder ===
class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim):
        super(Decoder, self).__init__()
        self.FC_hidden = nn.Linear(latent_dim, hidden_dim)
        self.FC_hidden2 = nn.Linear(hidden_dim, hidden_dim)
        self.FC_output = nn.Linear(hidden_dim, output_dim)
        self.LeakyReLU = nn.LeakyReLU(0.2)

    def forward(self, z):
        h = self.LeakyReLU(self.FC_hidden(z))
        h = self.LeakyReLU(self.FC_hidden2(h))
        x_hat = torch.sigmoid(self.FC_output(h))
        return x_hat.view(z.size(0), 3, 200, 200)

# === VAE ===
class VAE(nn.Module):
    def __init__(self, encoder, decoder):
        super(VAE, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def reparameterize(self, mean, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mean + eps * std

    def forward(self, x):
        mean, log_var = self.encoder(x)
        z = self.reparameterize(mean, log_var)
        x_hat = self.decoder(z)
        return x_hat, mean, log_var

# === Loss Function: SSIM×0.7 + (BCE+KLD)×0.3 ===
def hybrid_loss(x, x_hat, mean, log_var):
    bce = nn.functional.binary_cross_entropy(x_hat, x, reduction='mean')
    kld = -0.5 * torch.mean(1 + log_var - mean.pow(2) - log_var.exp())
    ssim_val = metrics.structural_similarity_index_measure(x_hat, x)
    loss = (1 - ssim_val) * 0.0 + (bce + kld) * 1
    return loss

# === Main ===
if __name__ == '__main__':
    # Paths
    dataset_path = './dataset/denoised_defect'
    dataset_path_val = './dataset/denoised_clean_images'

    # Parameters
    image_size = (200, 200)
    input_dim = 3 * image_size[0] * image_size[1]
    hidden_dim = 400
    latent_dim = 200
    batch_size = 100
    lr = 1e-5
    epochs = 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Transform
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor()
    ])

    # Datasets
    train_dataset = CustomImageDataset(dataset_path, transform)
    val_dataset = CustomImageDataset(dataset_path_val, transform)

    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Model
    encoder = Encoder(input_dim, hidden_dim, latent_dim)
    decoder = Decoder(latent_dim, hidden_dim, input_dim)
    model = VAE(encoder, decoder)

    if torch.cuda.device_count() > 1:
        print(f"使用 {torch.cuda.device_count()} 張 GPU 訓練")
        model = nn.DataParallel(model)

    model = model.to(device)

    optimizer = Adam(model.parameters(), lr=lr)

    # === Training Loop ===
    print("Start training VAE...")
    model.train()
    total_steps = epochs * len(train_loader)
    with tqdm(total=total_steps, desc="Training", unit="step") as pbar:
        for epoch in range(epochs):
            for train_batch, _ in train_loader:
                train_batch = train_batch.to(device)

                # 取得 validation batch 作為 baseline
                try:
                    val_batch, _ = next(val_loader_iter)
                except:
                    val_loader_iter = iter(val_loader)
                    val_batch, _ = next(val_loader_iter)

                val_batch = val_batch.to(device)

                # forward
                x_hat, mean, log_var = model(train_batch)

                # 計算 loss（以 validation 為基準來學習）
                loss = hybrid_loss(val_batch, x_hat, mean, log_var)

                # backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
                pbar.update(1)

            # if epoch % 20000 == 0:
            #     torch.save(model.state_dict(), f"vae_model_epoch_def_to_ori_nossim{epoch}.pth")
            #     print(f"模型已儲存：vae_model_epoch_def_to_ori_nossim{epoch}.pth")

    torch.save(model.state_dict(), "vae_model_final.pth")
    print("Training Complete!")