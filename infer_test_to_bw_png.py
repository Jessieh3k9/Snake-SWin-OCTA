import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from statistics import mean

from dataset import DataLoader_Producer
from models.SwinSnake import DSCNet, SwinSnake_Alter, SwinSnake_Dual
from monai.networks.nets import UNet, SegResNet, SwinUNETR, FlexUNet, DiNTS, TopologyInstance
from metrics import MetricsStatistics


class ModifiedModel(torch.nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model
        self.new_layer = torch.nn.Sigmoid()

    def forward(self, x):
        return self.new_layer(self.original_model(x))


def build_model(cfg, device):
    model_name = cfg["model_name"]
    if model_name == "SwinSnake_Alter":
        model = SwinSnake_Alter(
            img_ch=3,
            output_ch=1,
            layer_depth=cfg["layer_depth"],
            kernel_size=cfg["kernel_size"],
            extend_scope=cfg["extend_scope"],
            down_layer=cfg["down_layer"],
            rate=cfg["rate"],
            repeat_n=cfg["repeat_n"],
            device_id=cfg["device"],
        )
    elif model_name == "SwinSnake_Dual":
        model = SwinSnake_Dual(
            img_ch=3,
            output_ch=1,
            layer_depth=cfg["layer_depth"],
            kernel_size=cfg["kernel_size"],
            extend_scope=cfg["extend_scope"],
            rate=cfg["rate"],
            device_id=cfg["device"],
        )
    elif model_name == "DSCNet":
        model = DSCNet(
            img_ch=3,
            output_ch=1,
            layer_depth=cfg["layer_depth"],
            kernel_size=cfg["kernel_size"],
            extend_scope=cfg["extend_scope"],
            rate=cfg["rate"],
            device_id=cfg["device"],
        )
    elif model_name == "SwinUNETR":
        model = ModifiedModel(SwinUNETR(img_size=(512, 512), in_channels=3, out_channels=1, feature_size=24 * cfg["layer_depth"], spatial_dims=2))
    elif model_name == "UNet":
        channels = [2 ** x for x in range(8, 13)]
        model = ModifiedModel(UNet(in_channels=3, out_channels=1, spatial_dims=2, channels=channels, strides=[2] * 4))
    elif model_name == "SegResNet":
        model = ModifiedModel(SegResNet(in_channels=3, out_channels=1, spatial_dims=2))
    elif model_name == "FlexUNet":
        model = ModifiedModel(FlexUNet(in_channels=3, out_channels=1, spatial_dims=2, backbone="efficientnet-b4"))
    elif model_name == "DiNTS":
        dints_space = TopologyInstance(spatial_dims=2, device=f"cuda:{cfg['device']}")
        model = ModifiedModel(DiNTS(dints_space=dints_space, in_channels=3, num_classes=1, spatial_dims=2))
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    return model.to(device)


def infer_test_to_bw_png(cfg):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    device = torch.device(f"cuda:{cfg['device']}" if torch.cuda.is_available() else "cpu")

    is_resize = not ("SwinSnake" in cfg["model_name"] or "DSCNet" in cfg["model_name"])
    producer = DataLoader_Producer(
        fov=cfg["fov"],
        label_type=cfg["label_type"],
        batch_size=1,
        is_resize=is_resize,
    )
    _, _, test_loader = producer.get_data_loader_ipn_v2()

    model = build_model(cfg, device)
    state = torch.load(cfg["pth"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    metric_values = defaultdict(list)

    with torch.no_grad():
        for images, _labels, sample_ids in tqdm(test_loader, desc="Infer test set"):
            images = images.to(torch.float).to(device)
            labels = _labels.to(torch.float).to(device)
            preds = model(images)
            preds = (preds > cfg["threshold"]).to(torch.uint8)
            labels = (labels > 0.5).to(torch.uint8)

            # 计算指标
            if cfg.get("calc_metrics", True):
                metric_tool = MetricsStatistics()
                for metric_name in cfg["metrics"]:
                    score = metric_tool.func_dct[metric_name](preds[0, 0], labels[0, 0])
                    metric_values[metric_name].append(float(score))

            mask = preds[0, 0].cpu().numpy() * 255
            sample_id = str(sample_ids[0])
            cv2.imwrite(os.path.join(cfg["out_dir"], f"{sample_id}.png"), mask.astype(np.uint8))

    print(f"Done. Saved black/white PNG masks to: {cfg['out_dir']}")
    if cfg.get("calc_metrics", True):
        generate_test_metrics_txt(
            metric_values=metric_values,
            save_path=os.path.join(cfg["out_dir"], "test_metrics.txt"),
        )


def generate_test_metrics_txt(metric_values, save_path):
    metric_mean = {k: mean(v) for k, v in metric_values.items() if len(v) > 0}
    print("Test metrics:")
    for metric_name, value in metric_mean.items():
        print(f"  {metric_name}: {value:.6f}")

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("Test metrics (mean):\n")
        for metric_name, value in metric_mean.items():
            f.write(f"{metric_name}: {value:.6f}\n")
    print(f"Saved metrics file: {save_path}")


if __name__ == "__main__":
    # ====== 在这里直接改配置，不用传 args ======
    CONFIG = {
        "pth": "results/your_run/checkpoints/0100.pth",  # 必填：模型权重路径
        "out_dir": "test_bw_png",                        # 输出目录
        "device": "0",                                   # GPU 编号；没有 GPU 会自动用 CPU

        "fov": "3M",                                     # 3M 或 6M
        "label_type": "FAZ",                            # FAZ / Artery / Vein / Capillary / LargeVessel

        "model_name": "SwinSnake_Alter",                # 与权重对应
        "layer_depth": 3,
        "kernel_size": 11,
        "extend_scope": 1,
        "down_layer": "MaxPooling",
        "rate": 72,
        "repeat_n": 1,

        "threshold": 0.8,
        "calc_metrics": True,
        "metrics": ["Dice", "Jaccard", "Hausdorff", "Precision", "Recall", "Specificity"],
    }

    infer_test_to_bw_png(CONFIG)
