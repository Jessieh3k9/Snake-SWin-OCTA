import argparse
import os
import cv2
import torch
import numpy as np
from tqdm import tqdm

from dataset import DataLoader_Producer
from models.SwinSnake import DSCNet, SwinSnake_Alter, SwinSnake_Dual
from monai.networks.nets import UNet, SegResNet, SwinUNETR, FlexUNet, DiNTS, TopologyInstance


class ModifiedModel(torch.nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.original_model = original_model
        self.new_layer = torch.nn.Sigmoid()

    def forward(self, x):
        return self.new_layer(self.original_model(x))


def build_model(args, device):
    if args.model_name == "SwinSnake_Alter":
        model = SwinSnake_Alter(
            img_ch=3,
            output_ch=1,
            layer_depth=args.layer_depth,
            kernel_size=args.kernel_size,
            extend_scope=args.extend_scope,
            down_layer=args.down_layer,
            rate=args.rate,
            repeat_n=args.repeat_n,
            device_id=args.device,
        )
    elif args.model_name == "SwinSnake_Dual":
        model = SwinSnake_Dual(
            img_ch=3,
            output_ch=1,
            layer_depth=args.layer_depth,
            kernel_size=args.kernel_size,
            extend_scope=args.extend_scope,
            rate=args.rate,
            device_id=args.device,
        )
    elif args.model_name == "DSCNet":
        model = DSCNet(
            img_ch=3,
            output_ch=1,
            layer_depth=args.layer_depth,
            kernel_size=args.kernel_size,
            extend_scope=args.extend_scope,
            rate=args.rate,
            device_id=args.device,
        )
    elif args.model_name == "SwinUNETR":
        model = ModifiedModel(SwinUNETR(img_size=(512, 512), in_channels=3, out_channels=1, feature_size=24 * args.layer_depth, spatial_dims=2))
    elif args.model_name == "UNet":
        channels = [2 ** x for x in range(8, 13)]
        model = ModifiedModel(UNet(in_channels=3, out_channels=1, spatial_dims=2, channels=channels, strides=[2] * 4))
    elif args.model_name == "SegResNet":
        model = ModifiedModel(SegResNet(in_channels=3, out_channels=1, spatial_dims=2))
    elif args.model_name == "FlexUNet":
        model = ModifiedModel(FlexUNet(in_channels=3, out_channels=1, spatial_dims=2, backbone="efficientnet-b4"))
    elif args.model_name == "DiNTS":
        dints_space = TopologyInstance(spatial_dims=2, device=f"cuda:{args.device}")
        model = ModifiedModel(DiNTS(dints_space=dints_space, in_channels=3, num_classes=1, spatial_dims=2))
    else:
        raise ValueError(f"Unsupported model_name: {args.model_name}")

    return model.to(device)


def parse_args():
    parser = argparse.ArgumentParser(description="Infer test set and save black/white PNG masks")
    parser.add_argument("--pth", type=str, required=True, help="Path to trained .pth weights")
    parser.add_argument("--out_dir", type=str, default="test_bw_png", help="Output folder for predicted masks")
    parser.add_argument("--device", type=str, default="0")

    parser.add_argument("--fov", type=str, default="3M", choices=["3M", "6M"])
    parser.add_argument("--label_type", type=str, default="FAZ")

    parser.add_argument("--model_name", type=str, default="SwinSnake_Alter")
    parser.add_argument("--layer_depth", type=int, default=3)
    parser.add_argument("--kernel_size", type=int, default=11)
    parser.add_argument("--extend_scope", type=int, default=1)
    parser.add_argument("--down_layer", type=str, default="MaxPooling")
    parser.add_argument("--rate", type=int, default=72)
    parser.add_argument("--repeat_n", type=int, default=1)

    parser.add_argument("--threshold", type=float, default=0.8, help="Binarization threshold for prediction")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    is_resize = not ("SwinSnake" in args.model_name or "DSCNet" in args.model_name)
    producer = DataLoader_Producer(fov=args.fov, label_type=args.label_type, batch_size=1, is_resize=is_resize)
    _, _, test_loader = producer.get_data_loader_ipn_v2()

    model = build_model(args, device)
    state = torch.load(args.pth, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        for images, _labels, sample_ids in tqdm(test_loader, desc="Infer test set"):
            images = images.to(torch.float).to(device)
            preds = model(images)
            preds = (preds > args.threshold).to(torch.uint8)

            mask = preds[0, 0].cpu().numpy() * 255
            sample_id = str(sample_ids[0])
            cv2.imwrite(os.path.join(args.out_dir, f"{sample_id}.png"), mask.astype(np.uint8))

    print(f"Done. Saved black/white PNG masks to: {args.out_dir}")


if __name__ == "__main__":
    main()
