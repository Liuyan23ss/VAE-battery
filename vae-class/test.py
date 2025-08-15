import os
import csv
import datetime
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image
import torchmetrics.functional as metrics
import torchvision.transforms.functional as F
import matplotlib.pyplot as plt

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
        return image, self.img_files[idx]

# === Encoder ===
class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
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
        super().__init__()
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
        super().__init__()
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

# === 工具函數 ===
def save_comparison_image(ori_tensor, gen_tensor, save_path):
    ori_img = F.to_pil_image(ori_tensor.cpu())
    gen_img = F.to_pil_image(gen_tensor.cpu())
    combined = Image.new('RGB', (ori_img.width * 2, ori_img.height))
    combined.paste(ori_img, (0, 0))
    combined.paste(gen_img, (ori_img.width, 0))
    combined.save(save_path)

def create_output_dir(base_dir):
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    i = 1
    while True:
        folder_name = f"{date_str}_{i}"
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
            return folder_path
        i += 1

# === Main ===
if __name__ == '__main__':
    # Paths
    test_path = './test'    
    model_path = 'vae_model_final.pth'
    base_output_dir = './output'
    output_dir = create_output_dir(base_output_dir)

    # Parameters
    image_size = (200, 200)
    input_dim = 3 * image_size[0] * image_size[1]
    hidden_dim = 400
    latent_dim = 200
    batch_size = 10

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset & DataLoader
    transform = transforms.Compose([
        transforms.Resize(image_size), 
        transforms.ToTensor()
    ])
    test_dataset = CustomImageDataset(test_path, transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Model
    encoder = Encoder(input_dim, hidden_dim, latent_dim)
    decoder = Decoder(latent_dim, hidden_dim, input_dim)
    model = VAE(encoder, decoder).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # === SSIM Results CSV → MSE Results CSV ===
csv_path = os.path.join(output_dir, "mse_results.csv")
mse_defect = []
mse_flawless = []
with open(csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Filename", "Category", "MSE"])

    with torch.no_grad():
        for batch_idx, (x, filenames) in enumerate(tqdm(test_loader)):
            x = x.to(device)
            x_hat, _, _ = model(x)

            for i in range(x.size(0)):
                # 計算 MSE
                mse = nn.functional.mse_loss(x[i], x_hat[i]).item()

                # 類別判斷
                category = "defect" if "defect" in filenames[i].lower() else "flawless"
                if category == "defect":
                    mse_defect.append(mse)
                else:
                    mse_flawless.append(mse)

                # 儲存比對圖
                save_name = f"{os.path.splitext(filenames[i])[0]}_compare.png"
                save_path = os.path.join(output_dir, save_name)
                save_comparison_image(x[i], x_hat[i], save_path)

                # 寫入 CSV
                writer.writerow([filenames[i], category, f"{mse:.6f}"])

    # 統計資料寫入 CSV
    writer.writerow([])
    writer.writerow(["Category", "Mean", "Max", "Min"])
    if mse_flawless:
        writer.writerow([
            "flawless",
            f"{sum(mse_flawless)/len(mse_flawless):.6f}",
            f"{max(mse_flawless):.6f}",
            f"{min(mse_flawless):.6f}"
        ])
    if mse_defect:
        writer.writerow([
            "defect",
            f"{sum(mse_defect)/len(mse_defect):.6f}",
            f"{max(mse_defect):.6f}",
            f"{min(mse_defect):.6f}"
        ])

print(f"✅ CSV 儲存完成：{csv_path}")
# === MSE 分布圖 ===
plt.figure(figsize=(10, 6))
plt.hist(mse_flawless, bins=30, alpha=0.6, label='Flawless', color='green')
plt.hist(mse_defect, bins=30, alpha=0.6, label='Defect', color='red')
plt.xlabel('MSE')
plt.ylabel('Frequency')
plt.title('MSE Distribution: Flawless vs Defect')
plt.legend()
plt.grid(True)

hist_path = os.path.join(output_dir, "mse_histogram.png")
plt.savefig(hist_path)
plt.close()
print(f"📊 MSE 分布圖已儲存：{hist_path}")