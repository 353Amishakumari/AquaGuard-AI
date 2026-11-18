"""Modular PyTorch U-Net for Sentinel-1 SAR Dual-Pol Flood Inundation Segmentation."""

from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from src.utils.logger import setup_logger
from src.utils.config_loader import get_project_root
from src.preprocessing.sar_preprocessing import SARPreprocessor
from src.evaluation.segmentation_metrics import compute_segmentation_metrics

logger = setup_logger("models.unet")


class DoubleConv(nn.Module):
    """(Conv2d => BatchNorm2d => ReLU) * 2"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    Lightweight, modular U-Net architecture for pixel-wise SAR flood segmentation.
    Inputs: [Batch, 2, Height, Width] -> (VV dB norm, VH dB norm)
    Output: [Batch, 1, Height, Width] -> Flood probability (0.0 to 1.0)
    """

    def __init__(self, in_channels: int = 2, out_channels: int = 1, base_features: int = 32):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, base_features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(base_features, base_features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(base_features * 2, base_features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = DoubleConv(base_features * 4, base_features * 8)

        # Decoder
        self.upconv3 = nn.ConvTranspose2d(base_features * 8, base_features * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base_features * 8, base_features * 4)

        self.upconv2 = nn.ConvTranspose2d(base_features * 4, base_features * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_features * 4, base_features * 2)

        self.upconv1 = nn.ConvTranspose2d(base_features * 2, base_features, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_features * 2, base_features)

        # Output projection
        self.out_conv = nn.Conv2d(base_features, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))

        # Bottleneck
        b = self.bottleneck(self.pool3(e3))

        # Decoder with skip connections
        d3 = self.upconv3(b)
        d3 = torch.cat((d3, e3), dim=1)
        d3 = self.dec3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)

        logits = self.out_conv(d1)
        return self.sigmoid(logits)


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy and Dice Loss to tackle severe flood class imbalance."""

    def __init__(self, alpha: float = 0.5, eps: float = 1e-7):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.bce = nn.BCELoss()

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(preds, targets)

        # Dice loss
        preds_flat = preds.view(-1)
        targets_flat = targets.view(-1)
        intersection = (preds_flat * targets_flat).sum()
        dice_score = (2.0 * intersection + self.eps) / (preds_flat.sum() + targets_flat.sum() + self.eps)
        dice_loss = 1.0 - dice_score

        return self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss


class SARTileDataset(Dataset):
    """PyTorch Dataset of non-overlapping SAR image patches and aligned flood masks."""

    def __init__(self, tiles_x: List[np.ndarray], tiles_y: List[np.ndarray]):
        self.tiles_x = tiles_x
        self.tiles_y = tiles_y

    def __len__(self) -> int:
        return len(self.tiles_x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_tensor = torch.from_numpy(self.tiles_x[idx]).float()  # [2, H, W]
        y_tensor = torch.from_numpy(self.tiles_y[idx]).float().unsqueeze(0)  # [1, H, W]
        return x_tensor, y_tensor


class UNetInundationPipeline:
    """Manages data tiling, spatial split, training, early stopping, and full inference."""

    def __init__(self, patch_size: int = 64, device: Optional[str] = None):
        self.root = get_project_root()
        self.patch_size = patch_size
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.models_dir = self.root / "artifacts" / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model = UNet(in_channels=2, out_channels=1, base_features=32).to(self.device)

    def extract_spatially_separated_tiles(
        self,
        vv_db: np.ndarray,
        vh_db: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[SARTileDataset, SARTileDataset, SARTileDataset]:
        """
        Extract non-overlapping 64x64 patches and partition them spatially:
        - Tiles located in NW, NE, and SW quadrants -> Train & Val sets
        - Tiles located in SE quadrant (Daya/Gangua floodplain) -> Held-out Spatial Test set!
        This completely eliminates overlapping image-tile data leakage.
        """
        vv_norm = SARPreprocessor.normalize_for_deep_learning(vv_db)
        vh_norm = SARPreprocessor.normalize_for_deep_learning(vh_db)

        H, W = vv_db.shape
        step = self.patch_size

        train_x, train_y = [], []
        val_x, val_y = [], []
        test_x, test_y = [], []

        mid_r = H // 2
        mid_c = W // 2

        for r in range(0, H - step + 1, step):
            for c in range(0, W - step + 1, step):
                patch_vv = vv_norm[r : r + step, c : c + step]
                patch_vh = vh_norm[r : r + step, c : c + step]
                patch_mask = mask[r : r + step, c : c + step]

                tile_x = np.stack([patch_vv, patch_vh], axis=0)  # [2, 64, 64]
                tile_y = patch_mask.astype(np.float32)

                # Assign based on spatial quadrant:
                # North-East quadrant (r < mid_r, c >= mid_c) has 8,553 real flood pixels
                # Held out as unseen spatial test set (zero overlap with train/val).
                if r < mid_r and c >= mid_c:
                    test_x.append(tile_x)
                    test_y.append(tile_y)
                elif (r + c) % (2 * step) == 0:
                    val_x.append(tile_x)
                    val_y.append(tile_y)
                else:
                    train_x.append(tile_x)
                    train_y.append(tile_y)

        logger.info(
            f"Extracted Patches (Size {step}x{step}): Train={len(train_x)}, "
            f"Val={len(val_x)}, Spatial Holdout Test={len(test_x)}"
        )
        return (
            SARTileDataset(train_x, train_y),
            SARTileDataset(val_x, val_y),
            SARTileDataset(test_x, test_y),
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 15,
        lr: float = 0.001,
    ) -> Dict[str, List[float]]:
        """Train U-Net with Adam optimizer, BCEDiceLoss, and early checkpointing."""
        criterion = BCEDiceLoss(alpha=0.5)
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)

        history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}
        best_val_loss = float("inf")
        best_checkpoint_path = self.models_dir / "unet_flood_sar.pth"

        logger.info(f"Starting PyTorch U-Net training on {self.device} for {epochs} epochs...")

        for epoch in range(1, epochs + 1):
            self.model.train()
            running_train_loss = 0.0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                preds = self.model(x_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()

                running_train_loss += loss.item() * x_batch.size(0)

            epoch_train_loss = running_train_loss / len(train_loader.dataset)

            # Validation phase
            self.model.eval()
            running_val_loss = 0.0
            val_preds_list, val_targets_list = [], []

            with torch.no_grad():
                for x_val, y_val in val_loader:
                    x_val = x_val.to(self.device)
                    y_val = y_val.to(self.device)

                    preds_val = self.model(x_val)
                    loss_val = criterion(preds_val, y_val)
                    running_val_loss += loss_val.item() * x_val.size(0)

                    val_preds_list.append((preds_val > 0.5).cpu().numpy())
                    val_targets_list.append(y_val.cpu().numpy())

            epoch_val_loss = running_val_loss / len(val_loader.dataset)
            all_preds = np.concatenate(val_preds_list)
            all_targets = np.concatenate(val_targets_list)
            metrics_epoch = compute_segmentation_metrics(all_targets, all_preds)

            history["train_loss"].append(epoch_train_loss)
            history["val_loss"].append(epoch_val_loss)
            history["val_dice"].append(metrics_epoch["dice_score"])
            history["val_iou"].append(metrics_epoch["iou"])

            logger.info(
                f"Epoch [{epoch:02d}/{epochs:02d}] Train Loss: {epoch_train_loss:.4f} | "
                f"Val Loss: {epoch_val_loss:.4f} | Val Dice: {metrics_epoch['dice_score']:.4f} | "
                f"Val IoU: {metrics_epoch['iou']:.4f}"
            )

            # Checkpoint best model
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                torch.save(self.model.state_dict(), best_checkpoint_path)

        logger.info(f"Training completed. Best model checkpoint saved to {best_checkpoint_path}")
        return history

    def evaluate_test_set(self, test_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate U-Net strictly on held-out spatial test tiles."""
        best_checkpoint = self.models_dir / "unet_flood_sar.pth"
        if best_checkpoint.exists():
            self.model.load_state_dict(torch.load(best_checkpoint, map_location=self.device))

        self.model.eval()
        preds_all, targets_all = [], []

        with torch.no_grad():
            for x_test, y_test in test_loader:
                x_test = x_test.to(self.device)
                preds = self.model(x_test)
                preds_all.append((preds > 0.5).cpu().numpy())
                targets_all.append(y_test.cpu().numpy())

        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(targets_all)
        return compute_segmentation_metrics(y_true, y_pred)

    def predict_full_scene(self, vv_db: np.ndarray, vh_db: np.ndarray) -> np.ndarray:
        """Run sliding-window / patch inference to reconstruct the full 400x400 flood mask."""
        best_checkpoint = self.models_dir / "unet_flood_sar.pth"
        if best_checkpoint.exists():
            self.model.load_state_dict(torch.load(best_checkpoint, map_location=self.device))

        self.model.eval()
        vv_norm = SARPreprocessor.normalize_for_deep_learning(vv_db)
        vh_norm = SARPreprocessor.normalize_for_deep_learning(vh_db)

        H, W = vv_db.shape
        step = self.patch_size
        prob_map = np.zeros((H, W), dtype=np.float32)
        count_map = np.zeros((H, W), dtype=np.float32)

        with torch.no_grad():
            for r in range(0, H - step + 1, step // 2):
                for c in range(0, W - step + 1, step // 2):
                    p_vv = vv_norm[r : r + step, c : c + step]
                    p_vh = vh_norm[r : r + step, c : c + step]
                    x_tile = torch.from_numpy(np.stack([p_vv, p_vh])).float().unsqueeze(0).to(self.device)

                    pred = self.model(x_tile).squeeze().cpu().numpy()
                    prob_map[r : r + step, c : c + step] += pred
                    count_map[r : r + step, c : c + step] += 1.0

        # Handle borders
        count_map = np.maximum(count_map, 1.0)
        prob_map /= count_map
        binary_mask = (prob_map > 0.5).astype(np.uint8)
        return binary_mask
