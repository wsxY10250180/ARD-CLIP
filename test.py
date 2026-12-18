import argparse
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import warnings
from models.clip import load_clean_clip, TextFeatureBank
from models.knn import get_visual_match
from data.dataset import Dataset
from utils.utils import get_transform
from utils.metrics import ader_evaluator, get_gaussian_kernel
from utils.logger import get_logger
from utils.anomaly_memory import build_anomaly_visual_memory
from utils.func import *
from utils.normal_memory import build_visual_memory
from torch.nn import functional as F

warnings.filterwarnings("ignore")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_anomaly_score_map(score_map, image_path, data_root, output_root):
    """Save one anomaly score map as a float32 TIFF for visualizer.py.

    The output mirrors the image path relative to the dataset root, e.g.
    ``class/test/type/image.tiff``. The score map is resized to the original
    image size so that visualizer.py can overlay it without spatial mismatch.
    """
    image_path = Path(image_path).resolve()
    data_root = Path(data_root).resolve()
    try:
        relative_path = image_path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(
            f"Image path '{image_path}' is outside dataset root '{data_root}'"
        ) from exc

    with Image.open(image_path) as source_image:
        width, height = source_image.size

    score_map = score_map.detach().float()
    if score_map.ndim != 2:
        raise ValueError(
            f"Expected a 2D anomaly score map, got shape {tuple(score_map.shape)}"
        )
    score_map = F.interpolate(
        score_map.unsqueeze(0).unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    score_array = score_map.cpu().numpy().astype(np.float32)

    output_path = (Path(output_root) / relative_path).with_suffix(".tiff")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(score_array, mode="F").save(output_path, format="TIFF")


def test(args):
    setup_seed(args.seed)
    img_size = args.image_size
    save_path = os.path.join(args.save_path, args.log_name + '.txt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    logger = get_logger(save_path)
    logger.info(args)
    logger.info(f"Match: {args.match_strategy}")

    anomaly_map_root = (
        Path(args.anomaly_map_dir)
        if args.anomaly_map_dir is not None
        else Path(args.save_path) / "anomaly_maps"
    )
    anomaly_map_experiment_root = anomaly_map_root / args.log_name
    anomaly_map_seed_root = anomaly_map_experiment_root / f"seed={args.seed}"
    anomaly_map_dataset_root = anomaly_map_seed_root / args.dataset
    if not args.disable_anomaly_map_save:
        anomaly_map_dataset_root.mkdir(parents=True, exist_ok=True)
        logger.info(f"Anomaly maps: {anomaly_map_dataset_root}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, _ = load_clean_clip("ViT-L/14@336px", device=device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=20)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    TEXT_LAYERS = args.text_features_list
    VIS_LAYERS  = args.visual_features_list
    RES_LAYERS  = args.res_features_list
    ALL_LAYERS  = sorted(set(TEXT_LAYERS + VIS_LAYERS + RES_LAYERS))

    preprocess, target_transform = get_transform(args)
    test_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform,
                        dataset_name=args.dataset, mode='test')
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)

    logger.info("Initializing text feature bank...")
    text_bank = TextFeatureBank(model, device)
    logger.info("Initializing visual memory bank...")
    visual_memory, _ = build_visual_memory(model, args, preprocess, target_transform, device, ALL_LAYERS)
    logger.info("Initializing anomaly visual memory bank...")
    anomaly_visual_memory = build_anomaly_visual_memory(model, args.anomaly_ref_json, preprocess, target_transform, device, ALL_LAYERS)

    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)
    # ── Aggregate and upsample maps ───────────────────────────────────────
    def avg_upsample(maps):
        m = torch.stack(maps, dim=0).mean(dim=0)
        m = F.interpolate(m, size=(img_size, img_size), mode='bilinear')
        return gaussian_kernel(m)

    # ── Image-level scores ────────────────────────────────
    def top1pct(m):
        flat = m.flatten(1)
        k = max(1, int(flat.shape[1] * 0.01))
        return torch.sort(flat, dim=1, descending=True)[0][:, :k].mean(dim=1).unsqueeze(1)

    gt_list_px, pr_list_px, gt_list_sp, pr_list_sp = [], [], [], []
    current_cls = None
    metric_results = []

    for items in tqdm(test_dataloader, desc="Testing"):
        specie_name = items['specie_name'][0]
        if len(specie_name) == 0 or specie_name == 'good' or specie_name == 'ok':
            a_type = random.choice(list(anomaly_visual_memory[items['cls_name'][0]].keys()))
        else:
            a_type = specie_name
        if items['img_path'][0] == anomaly_visual_memory[items['cls_name'][0]][a_type]['image_path'][0]:
            continue

        image = items['img'].to(device)
        cls_name = items['cls_name']
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
        label = items['anomaly']

        if cls_name[0] != current_cls:
            if current_cls is not None:
                gt_px = torch.cat(gt_list_px, dim=0)[:, 0].cpu().numpy()
                pr_px = torch.cat(pr_list_px, dim=0)[:, 0].cpu().numpy()
                gt_sp = torch.cat(gt_list_sp).flatten().cpu().numpy()
                pr_sp = torch.cat(pr_list_sp).flatten().cpu().numpy()
                auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = ader_evaluator(pr_px, pr_sp, gt_px, gt_sp)
                result = {"Class": current_cls, "I-AUROC": auroc_sp, "I-AP": ap_sp, "I-F1": f1_sp,
                          "P-AUROC": auroc_px, "P-AP": ap_px, "P-F1": f1_px, "PRO": aupro_px}
                metric_results.append(result)
                logger.info(f" > {current_cls:<15} | I-AUC: {auroc_sp:.4f} | P-AUC: {auroc_px:.4f} | PRO: {aupro_px:.4f}")
                gt_list_px, pr_list_px, gt_list_sp, pr_list_sp = [], [], [], []
            current_cls = cls_name[0]

        with torch.no_grad():
            image_features, patch_features = model.encode_image(image, ALL_LAYERS, DPAM_layer=20)

            # ── Text residual preparation ─────────────────────────────────────────
            _, _, _, _, R_t_raw = text_bank.get_features()
            R_t = R_t_raw / R_t_raw.norm(dim=-1, keepdim=True)

            # ── Local (pixel-level) score maps ────────────────────────────────────
            maps_text, maps_vis = [], []

            for i, layer_num in enumerate(ALL_LAYERS):
                feat = patch_features[i][:, 1:, :]
                feat = feat / feat.norm(dim=-1, keepdim=True)
                B, L, D = feat.shape
                H_feat = int(L ** 0.5)

                ref_feat = F.normalize(visual_memory[cls_name[0]]['patch'][i], dim=-1)
                a_ref_patch = F.normalize(anomaly_visual_memory[cls_name[0]][a_type]['patch'][i], dim=-1)
                a_patches = a_ref_patch[anomaly_visual_memory[cls_name[0]][a_type]['patch_mask'].bool()]

                _, matched_ref = get_visual_match(feat=feat, ref_feat=ref_feat, strategy=args.match_strategy,
                                                  spatial_penalty=args.spatial_penalty, k_shot=args.k_shot,
                                                  device=device, use_sparse=args.use_sparse)

                if layer_num in TEXT_LAYERS:
                    score_text = (feat @ R_t.unsqueeze(-1)).squeeze(-1)
                    score_text = torch.clamp(score_text, min=0)
                    score_text_gate = compute_text_score_with_visual_repulsion(feat.squeeze(0), a_patches, matched_ref.squeeze(0), alpha=0.5)
                    score_text = score_text * score_text_gate
                    maps_text.append(score_text.view(B, 1, H_feat, H_feat))

                if layer_num in VIS_LAYERS:
                    score_vis = torch.norm(feat - matched_ref, p=2, dim=-1)
                    score_vis_gate = compute_visual_score_with_abnormal_repulsion(score_vis, feat.squeeze(0), a_patches, beta=0.5)
                    score_vis = score_vis * score_vis_gate
                    maps_vis.append(score_vis.view(B, 1, H_feat, H_feat))

            M_text = avg_upsample(maps_text)
            M_vis  = avg_upsample(maps_vis)

            # ── Pixel-level fusion ──────────────
            M = M_text * 0.1 + M_vis
            M = F.interpolate(M, size=(img_size, img_size), mode='bilinear')
            M = gaussian_kernel(M)
            if not args.disable_anomaly_map_save:
                save_anomaly_score_map(
                    score_map=M[0, 0],
                    image_path=items['img_path'][0],
                    data_root=args.data_path,
                    output_root=anomaly_map_dataset_root,
                )
            gt_list_px.append(gt_mask)
            pr_list_px.append(M)

            n_ref_cls_features = F.normalize(visual_memory[cls_name[0]]['global'], dim=-1)
            a_ref_cls_features = F.normalize(anomaly_visual_memory[cls_name[0]][a_type]['global'], dim=-1)
            feat_global = image_features / image_features.norm(dim=-1, keepdim=True)

            lam = 0.5

            # R_t_enh = R_t
            R_t_enh = R_t * lam + a_ref_cls_features * (1 - lam)
            R_t_enh = F.normalize(R_t_enh, dim=-1)
            s_text_cls = (feat_global.unsqueeze(1) @ R_t_enh.unsqueeze(-1)).squeeze(-1).squeeze(-1).unsqueeze(1)
            s_text_cls = torch.clamp(s_text_cls, min=0)

            s_text = 0.5 * top1pct(M_text) + 0.5 * s_text_cls
            s_vis  = top1pct(M_vis)
            s = (s_text + s_vis) / 2

            gt_list_sp.append(label)
            pr_list_sp.append(s.squeeze(1))

    # Last class
    if current_cls is not None:
        gt_px = torch.cat(gt_list_px, dim=0)[:, 0].cpu().numpy()
        pr_px = torch.cat(pr_list_px, dim=0)[:, 0].cpu().numpy()
        gt_sp = torch.cat(gt_list_sp).flatten().cpu().numpy()
        pr_sp = torch.cat(pr_list_sp).flatten().cpu().numpy()
        auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = ader_evaluator(pr_px, pr_sp, gt_px, gt_sp)
        result = {"Class": current_cls, "I-AUROC": auroc_sp, "I-AP": ap_sp, "I-F1": f1_sp,
                  "P-AUROC": auroc_px, "P-AP": ap_px, "P-F1": f1_px, "PRO": aupro_px}
        metric_results.append(result)
        logger.info(f" > {current_cls:<15} | I-AUC: {auroc_sp:.4f} | P-AUC: {auroc_px:.4f} | PRO: {aupro_px:.4f}")

    df = pd.DataFrame(metric_results)
    mean_row = df.mean(numeric_only=True)
    mean_row["Class"] = "AVERAGE"
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    df = df[["Class", "I-AUROC", "I-AP", "I-F1", "P-AUROC", "P-AP", "P-F1", "PRO"]]

    logger.info("\n" + "=" * 80)
    logger.info(f"RESULTS — {args.dataset} | {args.k_shot}-shot | match={args.match_strategy}")
    logger.info("-" * 80)
    logger.info(df.to_string(index=False, float_format="%.4f"))
    logger.info("=" * 80 + "\n")

    # csv_name = f"{args.dataset}_{args.k_shot}shot_seed{args.seed}.csv"
    # df.to_csv(os.path.join(os.path.dirname(save_path), csv_name), index=False)

    print("\n" + "=" * 80)
    print(df.to_string(index=False, float_format="%.4f"))
    print("=" * 80 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("ARD-CLIP Evaluation")

    # Data
    parser.add_argument('--dataset',    type=str, default='mvtec')
    parser.add_argument('--data_path',  type=str, default='/gpool/home/wangshaoxiong/dataset/mvtec')
    parser.add_argument('--save_path',  type=str, default='./results/')
    parser.add_argument('--log_name',  type=str, default='log')
    parser.add_argument('--image_size', type=int, default=518)
    parser.add_argument(
        '--anomaly_map_dir',
        type=str,
        default=None,
        help=(
            'Anomaly-map root; maps are saved under '
            '<root>/<log_name>/seed=<seed>/<dataset> '
            '(default root: <save_path>/anomaly_maps)'
        ),
    )
    parser.add_argument(
        '--disable_anomaly_map_save',
        action='store_true',
        help='Disable automatic float32 TIFF anomaly-map saving',
    )

    # Feature layers
    parser.add_argument('--text_features_list',   type=int, nargs='+', default=[24])
    parser.add_argument('--visual_features_list', type=int, nargs='+', default=[6, 12, 18, 24])
    parser.add_argument('--res_features_list',    type=int, nargs='+', default=[24])

    # Few-shot memory
    parser.add_argument('--k_shot',  type=int, default=1)
    parser.add_argument('--seed',    type=int, default=111,
                        help='Seed for reference selection (ignored if --ref_json is set)')
    parser.add_argument('--shuffle', action='store_true',
                        help='Shuffle training set before selecting references')
    parser.add_argument('--ref_json', type=str, default='./data/few_shot_records/mvtec_2shot_normal_samples.json',
                        help='JSON {cls: [img_path, ...]} for exact reference reproducibility')
    parser.add_argument('--anomaly_ref_json', type=str, default='./data/few_shot_records/mvtec_anormal_samples.json')

    # Matching
    parser.add_argument('--match_strategy',  type=str,  default='sparse_radial_knn')
    parser.add_argument('--spatial_penalty', type=float, default=0.01)
    parser.add_argument('--use_sparse',      action='store_true') # Redundant

    args = parser.parse_args()

    setup_seed(args.seed)
    test(args)
