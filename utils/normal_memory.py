from PIL import Image
import json
import torch

from tqdm import tqdm
from data.dataset import Dataset
import os


def _encode_ref_image(img_path, preprocess, model, all_features_list, device):
    '''Load one reference image from path and return (image_features, patch_features).'''
    img = Image.open(img_path).convert('RGB')
    image = preprocess(img).unsqueeze(0).to(device)
    return model.encode_image(image, all_features_list, DPAM_layer=20)


def build_visual_memory(model, args, preprocess, target_transform, device, all_features_list):
    '''Build a K-shot visual memory bank and its reference-path mapping.

    Reference image selection (priority order):
      1. --ref_json <path>  explicit JSON {cls: [img_path, ...]} — exact reproducibility
      2. auto-record        shuffle with --seed, save/reload from few_shot_records/ next to data dir

    Returns:
        memory_bank: Normal visual features grouped by class.
        selected_paths: Paths grouped by class, ordered exactly like the shots
            used to construct the feature bank.
    '''
    memory_bank = {}
    # Paths are appended only after their features have been encoded, so their
    # order always matches the shot order stored in the feature bank.
    selected_paths = {}

    if args.ref_json:
        # Fast path: paths are already known — load only the listed images directly.
        if not os.path.exists(args.ref_json):
            raise FileNotFoundError(f"--ref_json path not found: {args.ref_json}")
        print(f" > Loading few-shot record: {args.ref_json}")
        with open(args.ref_json, 'r') as f:
            ref_paths = json.load(f)  # {cls_name: [abs_img_path, ...]}

        model.eval()
        with torch.no_grad():
            for cls_name, paths in tqdm(ref_paths.items(), desc="Building memory bank"):
                for img_path in paths[:args.k_shot]:
                    image_features, patch_features = _encode_ref_image(
                        img_path, preprocess, model, all_features_list, device)

                    if cls_name not in memory_bank:
                        memory_bank[cls_name] = {
                            'patch': [[] for _ in range(len(patch_features))],
                            'global': [],
                        }
                    feat_g = image_features / image_features.norm(dim=-1, keepdim=True)
                    memory_bank[cls_name]['global'].append(feat_g)
                    for i, feat in enumerate(patch_features):
                        feat = feat[:, 1:, :]
                        feat = feat / feat.norm(dim=-1, keepdim=True)
                        memory_bank[cls_name]['patch'][i].append(feat)
                    selected_paths.setdefault(cls_name, []).append(img_path)

    else:
        # Slow path: no JSON provided — scan the training set, auto-select and record.
        train_data = Dataset(root=args.data_path, transform=preprocess,
                             target_transform=target_transform,
                             dataset_name=args.dataset, mode='train')
        record_dir = os.path.join(os.path.dirname(os.path.abspath(args.data_path)), "few_shot_records")
        os.makedirs(record_dir, exist_ok=True)
        record_filename = f"{args.dataset}_{args.k_shot}shot_seed{args.seed}_shuffle{args.shuffle}.json"
        record_path = os.path.join(record_dir, record_filename)

        selected_paths = {cls_name: [] for cls_name in train_data.obj_list}
        class_shot_counts = {cls_name: 0 for cls_name in train_data.obj_list}
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=1, shuffle=args.shuffle)

        print(f" > No record found. Selecting images (seed={args.seed}, shuffle={args.shuffle}) → {record_path}")
        model.eval()
        with torch.no_grad():
            for items in tqdm(train_dataloader, desc="Building memory bank"):
                cls_name = items['cls_name'][0]
                if items['anomaly'][0] != 0:
                    continue
                if class_shot_counts[cls_name] >= args.k_shot:
                    continue

                image = items['img'].to(device)
                image_features, patch_features = model.encode_image(image, all_features_list, DPAM_layer=20)

                if cls_name not in memory_bank:
                    memory_bank[cls_name] = {
                        'patch': [[] for _ in range(len(patch_features))],
                        'global': [],
                    }
                feat_g = image_features / image_features.norm(dim=-1, keepdim=True)
                memory_bank[cls_name]['global'].append(feat_g)
                for i, feat in enumerate(patch_features):
                    feat = feat[:, 1:, :]
                    feat = feat / feat.norm(dim=-1, keepdim=True)
                    memory_bank[cls_name]['patch'][i].append(feat)

                class_shot_counts[cls_name] += 1
                selected_paths[cls_name].append(items['img_path'][0])

                if all(count == args.k_shot for count in class_shot_counts.values()):
                    break

        with open(record_path, 'w') as f:
            json.dump(selected_paths, f, indent=4)
        print(f" > Saved few-shot record to {record_path}")

    # Stack along the shot dimension
    for cls_name in memory_bank:
        for i in range(len(memory_bank[cls_name]['patch'])):
            memory_bank[cls_name]['patch'][i] = torch.cat(memory_bank[cls_name]['patch'][i], dim=1)
        memory_bank[cls_name]['global'] = torch.cat(memory_bank[cls_name]['global'], dim=0).unsqueeze(0)

    return memory_bank, selected_paths
